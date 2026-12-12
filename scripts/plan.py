"""Plan base velocity commands for a frozen controller on one scenario, and record the run.

    python scripts/plan.py scenario=newrl_mpc:Push checkpoint=CHECKPOINT
    python scripts/plan.py scenario=newrl_mpc:Cone checkpoint=CHECKPOINT scenario.steps=200 cameras=rgb

Scenarios are presets in ``newrl_mpc.scenarios``: Drive, Push, Chair, Cone and Tire.
Writes ``out/<scenario>_seed<seed>/``: ``results.json`` with the summary and per-step
series, and ``paths.svg`` overlaying every plan's predicted path on the executed one,
which separates a bad plan from a good plan the controller failed to follow. The
mp4 viewer adds ``run.mp4`` and ``strip.jpg``; ``save_transitions=true`` adds
``transitions.pt``.
"""

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from newrl.algos.common.replay import ReplayBuffer, compact_observations, rollout_row
from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.core.env import StatefulEnvironment
from newrl.tasks.manipulation.drive import target_offset
from newrl.tasks.manipulation.upright import axis_height, upright_error
from newrl.projects import load_projects
from newrl.sensors import ContactSensorConfig
from newrl.utils.config import main as config_main
from newrl.utils.math import quat_rotate
from newrl.utils.status import viewer_url
from newrl.visualizations.configs import (
    BrowserViewerConfig, Mp4ViewerConfig, UsdViewerConfig, viewer_world_offsets,
)
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.command_planner import CommandMPC, CommandMPCConfig, format_timings
from newrl_mpc.overlay import write_path_svg
from newrl_mpc.report import frame_strip, write_results
from newrl_mpc.scenarios import Scenario
from newrl_mpc.spot import spot_channels

CTRL_STEPS = 10
NODE_STEPS = 10
SOLVED = 0.1
"""SUMO's success tolerance on the upright error."""


@dataclass
class PlanConfig:
    scenario: Scenario = field(metadata={"preset_group": "scenario"})
    checkpoint: str = ""
    """Controller checkpoint; required."""
    seed: int = 0
    draws: int = 48
    passes: int = 1
    """Refinement passes per plan."""
    command_rate_cost: float = 0.3
    arm_std: float = 0.1
    arm_rate_cost: float = 1.0
    proximity_weight: float | None = None
    """Override the upright gripper proximity weight (its cost at the 3 m cap)."""
    cameras: Literal["off", "rgb", "depth", "rgbd"] = "off"
    """Mount head and wrist cameras and record their frames."""
    viewer: Literal["off", "mp4", "browser", "usd"] = "mp4"
    """mp4 renders headlessly; browser serves a live view; usd writes a scene file."""
    save_transitions: bool = False
    profile: bool = True
    out: str = "recordings"

    def __post_init__(self) -> None:
        if self.draws < 1 or self.passes < 1 or self.seed < 0:
            raise ValueError("draws and passes must be positive and seed non-negative")
        if self.proximity_weight is not None and self.scenario.kind != "upright":
            raise ValueError("proximity_weight applies only to upright scenarios")


@dataclass
class Probe:
    """Bodies and task settings the run reads, resolved once."""

    mdp: object
    obj_name: str | None
    base: int
    obj: int | None
    gripper: int | None
    grip_point: tuple[float, float, float] | None


def build_task(config: PlanConfig, scenario: Scenario, outputs: tuple[str, ...]):
    task = scenario.task(history=4, episode_steps=scenario.steps + 1, cameras=outputs)
    task.mdp.seed = config.seed
    task.num_envs = 1
    if config.proximity_weight is not None:
        goal = task.mdp.rewards["goal"]
        terms = dict(goal.terms)
        terms["gripper_proximity"] = replace(terms["gripper_proximity"], weight=config.proximity_weight)
        task.mdp.rewards["goal"] = replace(goal, terms=terms)
    # The planner traces the base, and the object when there is one, from its rollouts.
    fields = [("robot", "body_pose_w")]
    if scenario.obj is not None:
        obj = scenario.obj
        # Which links touch the object. Sensor history is part of the simulator
        # checkpoint, so the planner's model carries the same sensor.
        task = replace(task, sensors={
            **task.sensors,
            f"{obj}_touch": ContactSensorConfig("robot", ".*", counterpart=obj),
        })
        fields += [(obj, "body_pose_w"), (f"{obj}_touch", "loaded")]
    task.output_physical_fields = (*task.output_physical_fields, *fields)
    return task


def make_probe(task, executor: StatefulEnvironment, scenario: Scenario) -> Probe:
    robot = executor.scene.entities["robot"]
    (base,), _ = robot.find_bodies(task.mdp.root_body)
    obj = None
    if scenario.obj is not None:
        obj = executor.scene.entities[scenario.obj].root_body_index(executor.model)
    gripper, grip_point = None, None
    if scenario.kind == "upright":
        (gripper,), _ = robot.find_bodies("arm_link_fngr")
        grip_point = dict(task.mdp.rewards["goal"].terms)["gripper_proximity"].point
    return Probe(mdp=task.mdp, obj_name=scenario.obj, base=base, obj=obj,
                 gripper=gripper, grip_point=grip_point)


def measure(kind: str, probe: Probe, executor: StatefulEnvironment, output) -> dict:
    """One step's readings: base position, plus the object or target measures for the kind."""
    state = output["physical_state"]
    base = state["robot", "body_pose_w"][0, probe.base]
    row = {"base": [float(base[0]), float(base[1])]}
    if kind == "drive":
        row["distance"] = float(target_offset(state, executor.mdp_state, "robot", probe.base).norm())
        return row
    pose = state[probe.obj_name, "body_pose_w"][0, probe.obj]
    row["object"] = [float(pose[0]), float(pose[1])]
    if kind == "move":
        goal = executor.mdp_state["goal_xy"][0]
        row["distance"] = float((goal - pose[:2]).norm())
        x, y = pose[3:5].tolist()
        # Tilt from the object's up axis against world up.
        row["tilt"] = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        return row
    error = upright_error(axis_height(pose[3:7], probe.mdp.upright_axis), probe.mdp.upright)
    point = pose[:3] + quat_rotate(pose[3:7], pose.new_tensor(probe.grip_point))
    gripper = state["robot", "body_pose_w"][0, probe.gripper]
    row["upright_error"] = float(error)
    row["gripper_distance"] = float((point - gripper[:3]).norm())
    return row


def summarize(kind: str, series: list[dict], ended: str | None) -> dict:
    final = series[-1]
    summary = {
        "steps": len(series) - 1,
        "seconds": series[-1]["t"],
        "ended": ended,
        "initial_distance": series[0].get("distance"),
        "final_distance": final.get("distance"),
    }
    if kind == "upright":
        solved_at = next((row["t"] for row in series if row["upright_error"] <= SOLVED), None)
        summary |= {
            "solved": final["upright_error"] <= SOLVED,
            "first_solved_s": solved_at,
            "initial_error": series[0]["upright_error"],
            "final_error": final["upright_error"],
            "min_gripper_distance": min(row["gripper_distance"] for row in series),
        }
    if kind == "move":
        start = series[0]["object"]
        summary["moved"] = math.dist(start, series[-1]["object"])
        summary["max_tilt"] = max(row["tilt"] for row in series)
        summary["final_tilt"] = final["tilt"]
    return summary


def report(kind: str, name: str, summary: dict, drift: list[float], timings: dict, planner_plans: int) -> None:
    if kind == "drive":
        print(f"start {summary['initial_distance']:.2f} m -> end {summary['final_distance']:.2f} m"
              f"   plans {planner_plans}")
    elif kind == "move":
        print(f"{name} to goal {summary['initial_distance']:.2f} m -> {summary['final_distance']:.2f} m"
              f"   {name} moved {summary['moved']:.2f} m   plans {planner_plans}")
        print(f"{name} tilt: max {summary['max_tilt']:.0f} deg, at the end {summary['final_tilt']:.0f} deg")
    else:
        print(f"upright error {summary['initial_error']:.2f} -> {summary['final_error']:.2f}"
              f"   solved {summary['solved']} (first at {summary['first_solved_s']})"
              f"   ended {summary['ended']}")
        print(f"closest gripper approach {summary['min_gripper_distance']:.2f} m")
    if drift:
        print(f"predicted vs executed path over each plan's own {CTRL_STEPS} steps: "
              f"mean {sum(drift) / len(drift) * 100:.1f} cm, max {max(drift) * 100:.1f} cm")
    print(format_timings(timings))


@config_main(PlanConfig)
def main(config: PlanConfig) -> None:
    if not config.checkpoint:
        raise ValueError("checkpoint=PATH is required")
    scenario = config.scenario
    outputs = {"off": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[config.cameras]
    out = Path(config.out) / f"{scenario.name}_seed{config.seed}"
    out.mkdir(parents=True, exist_ok=True)
    task = build_task(config, scenario, outputs)
    executor = StatefulEnvironment(task)
    probe = make_probe(task, executor, scenario)
    frames = CameraRecorder(executor, out, scenario.steps) if outputs else None
    replay = ReplayBuffer(
        scenario.steps, executor.num_envs, "cpu", compact=compact_observations(executor),
    ) if config.save_transitions else None
    controller = load_controller(config.checkpoint, executor)
    link_names = [name.rsplit("/", 1)[-1] for name in executor.scene.entities["robot"].body_names]
    planner_config = CommandMPCConfig(
        num_samples=config.draws + 1,
        horizon_steps=scenario.horizon_steps,
        max_iterations=config.passes,
        node_steps=NODE_STEPS,
        ctrl_steps=CTRL_STEPS,
        path_entity=scenario.obj or "robot",
        record_predicted_path=True,
        profile=config.profile,
        profile_environment=config.profile,
        seed=config.seed,
    )
    channels = spot_channels(
        velocity_rate_cost=config.command_rate_cost, arm=scenario.arm,
        arm_std=config.arm_std, arm_rate_cost=config.arm_rate_cost,
    )
    planner = CommandMPC(planner_config, task, config.checkpoint, channels)

    viewer = None
    if config.viewer != "off":
        viewer_config = {
            "mp4": lambda: Mp4ViewerConfig(path=str(out / "run.mp4")),
            "browser": lambda: BrowserViewerConfig(task_visualizations=False),
            "usd": lambda: UsdViewerConfig(path=str(out / "run.usd")),
        }[config.viewer]()
        viewer = viewer_config.build(executor)
        viewer.set_model(executor.model)
        viewer.set_world_offsets(viewer_world_offsets(executor.config.terrain, 1))
        url = viewer_url(viewer)
        if url is not None:
            print(f"Open {url} to watch.", flush=True)

    def record(step: int) -> None:
        if viewer is not None:
            viewer.begin_frame(step * executor.control_dt)
            viewer.log_state(executor.state)
            viewer.end_frame()

    output = executor.reset()
    carry = learner_reset(controller, output)
    goal = None
    if scenario.kind == "drive":
        goal = tuple(float(v) for v in executor.mdp_state["target_xy"][0])
    elif scenario.kind == "move":
        goal = tuple(float(v) for v in executor.mdp_state["goal_xy"][0])
    series = [{"t": 0.0, **measure(scenario.kind, probe, executor, output)}]
    print(f"{scenario.name}: {config.draws} draws, {scenario.steps} steps")
    record(0)

    predicted = []
    commands, plans, touches, ended = None, 0, None, None
    steps = 0
    try:
        for step in range(scenario.steps):
            if frames is not None:
                frames.record(output, step)
            steps = step + 1
            if step % CTRL_STEPS == 0:
                sim, checkpoint = executor.snapshot()
                commands, _ = planner.plan(sim, checkpoint, output)
                plans += 1
                if planner.predicted is not None:
                    predicted.append([(float(x), float(y)) for x, y in planner.predicted])
            command = commands[step % CTRL_STEPS]
            row = planner.apply_command(carry.clone(), command[None])
            decision = controller.act(row, deterministic=True)
            previous = output.select("observation", "mdp_state").clone()
            output = executor.step_(decision)["next"]
            if replay is not None:
                collected = rollout_row(previous, decision, output)
                if replay.storage is None:
                    replay.build(collected)
                replay.add(collected)
            carry = output.select(*carry.keys())
            entry = {
                "t": (step + 1) * executor.control_dt,
                **measure(scenario.kind, probe, executor, output),
                "velocity_command": [float(v) for v in command[:3]],
            }
            if scenario.arm:
                entry["arm_command"] = [float(v) for v in command[3:]]
            if scenario.obj is not None:
                touched = output["physical_state", f"{scenario.obj}_touch", "loaded"][0]
                touches = touched.long() if touches is None else touches + touched.long()
                entry["touching"] = [link_names[i] for i in touched.nonzero().flatten().tolist()]
            series.append(entry)
            record(step + 1)
            if bool(output["done"].any()):
                ended = "terminated" if bool(output["terminated"].any()) else "truncated"
                break
    finally:
        if viewer is not None:
            viewer.close()
        if frames is not None:
            frames.close(steps)
        if replay is not None and replay.filled:
            metadata = replay.save(out / "transitions.pt")
            print(f"transitions: {out}/transitions.pt ({metadata['steps']} steps)")

    # Drift: how far each plan's predicted path strayed from the executed one over
    # the steps it was run for. The overlay shows it; this measures it.
    key = "object" if scenario.obj is not None else "base"
    path = [tuple(row[key]) for row in series]
    drift = [
        ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        for index, plan in enumerate(predicted)
        for (px, py), (ax, ay) in zip(
            plan[:CTRL_STEPS], path[index * CTRL_STEPS + 1:(index + 1) * CTRL_STEPS + 1],
        )
    ]
    summary = summarize(scenario.kind, series, ended)
    contact = {}
    if touches is not None:
        contact = {
            link_names[i]: int(count) / steps
            for i, count in enumerate(touches.tolist()) if count
        }
        summary["contact_share"] = dict(sorted(contact.items(), key=lambda kv: -kv[1]))
    timings = planner.timings()
    report(scenario.kind, scenario.obj or "base", summary, drift, timings, plans)
    if contact:
        print("contact, share of steps: " + ", ".join(f"{k} {v:.0%}" for k, v in list(contact.items())[:4]))

    traces = {"base": [tuple(row["base"]) for row in series]}
    if scenario.obj is not None:
        traces[scenario.obj] = [tuple(row["object"]) for row in series]
    svg = write_path_svg(out / "paths.svg", traces=traces, predicted=predicted, target=goal)
    if viewer is not None and config.viewer == "mp4":
        frame_strip(out / "run.mp4", out / "strip.jpg")
    results = {
        "scenario": scenario.name,
        "seed": config.seed,
        "checkpoint": Path(config.checkpoint).name,
        "planner": {
            "draws": config.draws, "horizon_steps": scenario.horizon_steps,
            "iterations": config.passes, "arm": scenario.arm, "arm_std": config.arm_std,
            "arm_rate_cost": config.arm_rate_cost, "velocity_rate_cost": config.command_rate_cost,
            "proximity_weight": config.proximity_weight,
        },
        "summary": summary,
        "timings_ms_per_plan": {
            name: {"gpu": gpu, "cpu": cpu, "calls": calls} for name, (gpu, cpu, calls) in timings.items()
        },
        "series": series,
    }
    write_results(out / "results.json", results)
    print(f"results: {out}/   overlay: {svg}")


if __name__ == "__main__":
    load_projects()
    main()
