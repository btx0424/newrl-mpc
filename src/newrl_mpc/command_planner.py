"""Sampling MPC over the commands of a frozen low-level controller."""

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from time import perf_counter

import torch
from tensordict import TensorDict

from newrl.core.configs import EnvironmentConfig
from newrl.control import load_controller
from newrl.core.env import StatelessEnvironment
from newrl.utils.profiling import StageProfiler

from newrl_mpc.cameras import without_camera_data, without_cameras


@dataclass(frozen=True)
class CommandChannel:
    """One MDP command field the planner drives.

    ``field`` names both the MDP state field, written through the step's
    ``command`` input, and the term of the controller's ``command`` observation
    group that reports it. ``bounds`` clamps each column, normally to the range
    the controller trained on, and ``std`` is the knot noise per column in the
    command's own units. ``rate_cost`` penalizes the mean squared
    step-to-step change of the command; without it the search is bang-bang,
    since nothing in a distance cost prefers a smooth command to a saturated
    one, and for an arm that means swinging it as fast as the drives allow.
    """

    field: str
    bounds: tuple[tuple[float, float], ...]
    std: tuple[float, ...]
    rate_cost: float = 0.0

    def __post_init__(self) -> None:
        if len(self.std) != len(self.bounds):
            raise ValueError(f"{self.field}: give one std per bounded column")
        if any(low > high for low, high in self.bounds) or min(self.std) < 0:
            raise ValueError(f"{self.field}: bounds must be ordered and std nonnegative")
        if self.rate_cost < 0:
            raise ValueError(f"{self.field}: rate_cost must be nonnegative")


@dataclass
class CommandMPCConfig:
    num_samples: int = 64
    """Draws per iteration; draw 0 scores the warm-started plan itself."""
    horizon_steps: int = 50
    node_steps: int = 10
    ctrl_steps: int = 10
    max_iterations: int = 4
    std_growth: float = 2.0
    """Noise multiplier at the last knot: later knots are less constrained."""
    noise_decay: float = 0.8
    std_gamma: float = 0.5
    min_std: float = 1e-3
    elite_ratio: float = 0.2
    terminal_scale: float = 1.0
    path_entity: str = "robot"
    """Entity whose planar path ``record_predicted_path`` traces."""
    record_predicted_path: bool = False
    """Roll the chosen plan out once more and keep the path it predicts.

    One extra rollout per plan. What the planner expected to happen is the
    thing to compare against what did, and it is the only way to tell a bad
    plan from a good plan the controller failed to follow.
    """
    profile: bool = True
    """Time each planning stage on the CPU and the CUDA stream.

    Events are recorded asynchronously and read only by
    :meth:`CommandMPC.timings`, so the planner never synchronizes per stage.
    """
    profile_environment: bool = True
    """Also time the planner environment's own stages inside each rollout."""
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_samples < 3 or self.horizon_steps < 1 or self.node_steps < 1:
            raise ValueError("Need num_samples >= 3 and positive horizon/node steps")
        if not 1 <= self.ctrl_steps <= self.horizon_steps:
            raise ValueError("ctrl_steps must lie in [1, horizon_steps]")
        if self.profile_environment and not self.profile:
            raise ValueError("profile_environment requires profile")


PLANNER_STAGES = ("sample", "rollout", "policy", "cost", "refit", "predict")
"""Stages :class:`CommandMPC` times itself; the rest come from the environment."""


class _ScheduledController:
    """Run a frozen controller on a per-step command schedule."""

    def __init__(self, planner: "CommandMPC", schedule: torch.Tensor) -> None:
        self.planner = planner
        self.schedule = schedule
        self.step = 0

    def __call__(self, row: TensorDict) -> TensorDict:
        row = self.planner.apply_command(row, self.schedule[:, self.step])
        self.step += 1
        with self.planner.stage("policy"):
            return self.planner.controller.act(row, deterministic=True)


class CommandMPC:
    """Plan command splines for a frozen low-level controller.

    The decision variables are the controller's commands, so the plan is
    written in the terms the controller was trained to follow. Each step's
    command reaches the environment through the step input's ``command``
    entry, so the action component, the MDP and its rewards see the planned
    command, and the controller sees it in its observation. The controller's
    own state, its previous actions and action filter, lives in the simulator
    checkpoint, so every draw branches from the executed state correctly.
    """

    def __init__(
        self,
        config: CommandMPCConfig,
        env_config: EnvironmentConfig,
        checkpoint: str,
        channels: Sequence[CommandChannel],
    ) -> None:
        self.config = config
        self.channels = tuple(channels)
        self._executed = env_config
        self.num_draws = config.num_samples - 1
        # Exploding draws are an expected sampling outcome, scored as infinite
        # below. The caller owns execution, so the planner holds only this model.
        self.planner = StatelessEnvironment(
            replace(without_cameras(env_config), num_envs=self.num_draws), nan_guard=False
        )
        self.controller = load_controller(checkpoint, self.planner)
        self.device = self.planner.device
        self.profiler = StageProfiler(self.device) if config.profile else None
        if config.profile_environment:
            self.planner.profiler = self.profiler
        self._plans = 0
        self._plan_seconds = 0.0

        unknown = {c.field for c in self.channels} - set(self.planner.mdp.command_fields)
        if unknown:
            raise ValueError(f"The task takes no external command {sorted(unknown)}")
        offsets = self._observation_offsets(self.planner)
        self._layout: list[tuple[str, slice, slice]] = []
        column = 0
        for channel in self.channels:
            width = len(channel.bounds)
            start, observed = offsets[channel.field]
            if observed != width:
                raise ValueError(
                    f"{channel.field}: {width} bounds for a {observed}-wide command"
                )
            self._layout.append(
                (channel.field, slice(column, column + width), slice(start, start + width))
            )
            column += width
        self.nu = column
        limits = torch.tensor(
            [bound for channel in self.channels for bound in channel.bounds],
            device=self.device, dtype=torch.float32,
        )
        self.lower, self.upper = limits[:, 0], limits[:, 1]
        self.tile = torch.zeros(self.num_draws, dtype=torch.long, device=self.device)

        # Knot interpolation: one row of node weights per step, linear, holding
        # the last knot past the horizon.
        num_nodes = -(-config.horizon_steps // config.node_steps) + 1
        self.num_nodes = num_nodes
        span = config.ctrl_steps + (num_nodes - 1) * config.node_steps + 1
        steps = torch.arange(span, dtype=torch.float64)
        node = torch.clamp(
            torch.div(steps, config.node_steps, rounding_mode="floor"), max=num_nodes - 1
        ).long()
        phase = torch.clamp(steps / config.node_steps - node, max=1.0)
        basis = torch.zeros(span, num_nodes, dtype=torch.float64)
        basis[torch.arange(span), node] += 1 - phase
        basis[torch.arange(span), (node + 1).clamp(max=num_nodes - 1)] += phase
        self.basis = basis.float().to(self.device)
        # Warm start: the next plan's knots are this plan's spline evaluated
        # ctrl_steps later. Past the horizon that holds the last knot, which
        # keeps an arm where the plan left it rather than pulling it to zero.
        self.shift = basis[config.ctrl_steps:: config.node_steps].float().to(self.device)

        # The first knot holds the command already being executed, so it carries
        # no noise; later knots explore more.
        ramp = torch.clamp(
            torch.arange(num_nodes - 1)
            / max(config.horizon_steps // config.node_steps - 1, 1),
            max=1.0,
        )
        growth = torch.cat([torch.zeros(1), config.std_growth**ramp]).to(self.device)
        column_std = torch.tensor(
            [std for channel in self.channels for std in channel.std],
            device=self.device, dtype=torch.float32,
        )
        self.node_std = growth[:, None] * column_std
        self.nodes: torch.Tensor | None = None
        self.generator = torch.Generator(self.device).manual_seed(config.seed)
        self.predicted: torch.Tensor | None = None
        self._path: torch.Tensor | None = None
        if config.record_predicted_path:
            entity = self.planner.scene.entities[config.path_entity]
            self.path_body = entity.root_body_index(self.planner.model)
        self._rate_cost = torch.tensor(
            [channel.rate_cost for channel in self.channels for _ in channel.bounds],
            device=self.device, dtype=torch.float32,
        )
        # A world that ends stops earning reward, and a task whose rewards are
        # costs (all at most zero) would then score ending, falling included,
        # above carrying on. Score every step after an ending at the worst
        # reward the task can give, from the bounds its terms declare.
        self._floor = sum(group.range[0] for group in self.planner.mdp.rewards.values())
        if not torch.isfinite(torch.tensor(self._floor)):
            raise ValueError(
                "Planning needs every reward term to declare a finite lower bound, "
                "which scores the steps after a world ends"
            )

    @staticmethod
    def _observation_offsets(env: StatelessEnvironment) -> dict[str, tuple[int, int]]:
        """Start column and width of each term in the command observation group."""
        offsets, column = {}, 0
        for name, term in env.mdp.observations["command"].terms:
            width = int(torch.Size(term.shape).numel())
            offsets[name] = (column, width)
            column += width
        return offsets

    def stage(self, name: str) -> AbstractContextManager[None]:
        return nullcontext() if self.profiler is None else self.profiler.stage(name)

    def current(self, mdp: TensorDict) -> torch.Tensor:
        """The commands ``[nu]`` world 0 of an MDP checkpoint is executing."""
        return torch.cat([mdp[field][0] for field, _, _ in self._layout]).to(self.device)

    def apply_command(self, row: TensorDict, command: torch.Tensor) -> TensorDict:
        """Make ``command`` ``[n, nu]`` the one ``row``'s step executes.

        The controller reads it from the row's observation; the environment
        writes it into the MDP state through the ``command`` step input, so
        the action component and the rewards see the same command.
        """
        observation = row["observation", "command"]
        inputs = {}
        for field, columns, observed in self._layout:
            observation[:, observed] = command[:, columns]
            inputs[field] = command[:, columns]
        row["command"] = TensorDict(inputs, batch_size=row.batch_size)
        return row

    def commands(self, nodes: torch.Tensor, steps: int) -> torch.Tensor:
        """Clamped per-step commands from knots ``[n, nodes, nu]``."""
        schedule = torch.einsum("sk,nku->nsu", self.basis[:steps], nodes)
        return schedule.clamp(min=self.lower, max=self.upper)

    def _costs(
        self, sim: TensorDict, mdp: TensorDict, output: TensorDict, schedule: torch.Tensor,
    ) -> torch.Tensor:
        with self.stage("rollout"):
            _, _, rows = self.planner.rollout_policy(
                sim, mdp, _ScheduledController(self, schedule), initial_output=output,
                steps=schedule.shape[1], snapshot_final=False,
            )
        if self.config.record_predicted_path:
            entity = self.config.path_entity
            self._path = rows["next", "physical_state", entity, "body_pose_w"][0, :, self.path_body, :2].clone()
        with self.stage("cost"):
            reward = sum(value.sum(-1) for value in rows["next", "reward"].values())
            reward = torch.where(rows["valid"].squeeze(-1), reward, self._floor)
            weights = torch.ones(reward.shape[1], device=self.device)
            weights[-1] = self.config.terminal_scale
            cost = -(reward * weights).sum(-1) / reward.shape[1]
            rate = schedule.diff(dim=1).square().mean(1)
            cost = cost + (rate * self._rate_cost).sum(-1)
            return torch.where(torch.isfinite(cost), cost, torch.inf)

    def plan(
        self, sim: TensorDict, mdp: TensorDict, output: TensorDict
    ) -> tuple[torch.Tensor, dict]:
        """Refine the plan from one executed checkpoint.

        Returns the next ``ctrl_steps`` commands ``[ctrl_steps, nu]`` and a
        summary of the search.
        """
        began = perf_counter()
        config, D = self.config, self.num_draws
        if self.nodes is None:
            # Start from what is executing, so an arm held at its reset pose
            # stays there until a draw finds a reason to move it.
            self.nodes = self.current(mdp).expand(self.num_nodes, -1).clone()
        sim, output = (without_camera_data(self._executed, t) for t in (sim, output))
        tiled = sim[self.tile], mdp[self.tile], output[self.tile]
        std = self.node_std.clone()
        center = self.nodes.clone()
        elite = max(2, int(config.elite_ratio * D))
        best_cost = plan_cost = float("inf")
        for _ in range(config.max_iterations):
            with self.stage("sample"):
                noise = std * torch.randn(
                    D, self.num_nodes, self.nu, device=self.device, generator=self.generator
                )
                noise[0] = 0  # draw 0 scores the warm-started plan itself
                schedule = self.commands(center + noise, config.horizon_steps)
            cost = self._costs(*tiled, schedule)
            with self.stage("refit"):
                order = cost.argsort()
                elites = cost[order[:elite]]
                if not torch.isfinite(elites).all():
                    raise RuntimeError("Elite draws diverged; reduce the command std")
                temperature = elites.std(correction=0) + 1e-9
                plan_cost, best_cost = float(cost[0]), float(elites[0])
                # Softmax over the elites only; the remaining draws get zero weight.
                elite_cost = torch.full_like(cost, torch.inf)
                elite_cost[order[:elite]] = elites
                weights = torch.softmax(-(elite_cost - elites[0]) / temperature, dim=0)
                weights = weights[:, None, None]
                std = torch.clamp(std * config.noise_decay, min=config.min_std)
                spread = (weights * noise.square()).sum(0)
                refit = torch.sqrt(
                    (1 - config.std_gamma) * std.square() + config.std_gamma * spread
                )
                std = torch.where(self.node_std > 0, refit.clamp(min=config.min_std), 0.0)
                # Clamp the knots, not just the commands they interpolate: knots
                # outside the bounds all map to the same saturated command, so the
                # search would drift arbitrarily far out and warm-starting the next
                # plan from them would start it saturated.
                center = (center + (weights * noise).sum(0)).clamp(
                    min=self.lower, max=self.upper
                )

        if config.record_predicted_path:
            # Draw 0 of the last pass already simulated the plan it scored: the
            # centre before that pass's weighted update. Reusing its path costs
            # nothing, where re-rolling the final centre cost a full pass.
            self.predicted = self._path
        commands = self.commands(center.unsqueeze(0), config.ctrl_steps)[0]
        self.nodes = torch.einsum("jk,ku->ju", self.shift, center)
        self._plans += 1
        self._plan_seconds += perf_counter() - began
        return commands, {"plan_cost": plan_cost, "best_cost": best_cost}

    def timings(self) -> dict[str, tuple[float, float, float]]:
        """Per plan: (CUDA stream ms, CPU wall ms, calls) by stage, plus ``plan``.

        ``plan`` is the wall time of :meth:`plan` itself and is kept with
        profiling off, so the two can be compared. Synchronizes the device.
        """
        if not self._plans:
            return {}
        plans = self._plans
        rows = {
            name: (stream / plans, host / plans, calls / plans)
            for name, (stream, host, calls) in (
                self.profiler.totals().items() if self.profiler is not None else ()
            )
        }
        rows["plan"] = (float("nan"), 1000 * self._plan_seconds / plans, 1.0)
        return rows

    def reset(self) -> None:
        self.nodes = None


def format_timings(timings: dict[str, tuple[float, float, float]]) -> str:
    """A per-plan stage table: planner stages first, then the environment's."""
    if not timings:
        return "no plans"
    order = [name for name in ("plan", *PLANNER_STAGES) if name in timings]
    order += sorted(name for name in timings if name not in order)
    lines = [f"{'stage':22s} {'GPU ms':>9s} {'CPU ms':>9s} {'calls':>7s}   per plan"]
    for name in order:
        stream, host, calls = timings[name]
        gpu = "-" if stream != stream else f"{stream:9.1f}"
        indent = "" if name == "plan" or name in PLANNER_STAGES else "  env/"
        lines.append(f"{indent + name:22s} {gpu:>9s} {host:9.1f} {calls:7.0f}")
    return "\n".join(lines)
