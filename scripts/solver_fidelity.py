"""Does a cheaper solver setting predict the same horizon outcomes as a converged one?

Loads the executor checkpoints and executed actions of an MPC run (`--run`, an npz
from carry.py/climb.py with its `.checkpoints.pt`). From each checkpoint, the executed actions and `--draws` noisy variants (linear knots every
5 steps, std `--std` rad, as the planner samples) are rolled out for `--horizon`
steps at each tested setting and at a reference setting. Reported per setting:

  pelvis     mean end-of-horizon pelvis distance to the reference rollout (executed actions)
  cost err   mean |cost - reference cost| over all draws (planner cost units)
  rank       mean Spearman correlation of draw costs with the reference
  top20      mean overlap of the best 20% of draws with the reference's best 20%

  .venv/bin/python scripts/solver_fidelity.py --task climb --run outputs/climb_steel_patches_12.npz \
      --solver steel --test 4 8 12 25 50 --reference 200
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from newrl.core.env import StatelessEnvironment
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig
from newrl_mpc.tasks import G1Carry, G1Climb


def solver_config(name: str, iterations: int, friction: str = "patches"):
    if name == "steel":
        return SteelSimConfig(iterations=iterations, articulation_constraint_max=512, friction=friction)
    return MujocoSimConfig(nconmax=120, njmax=500, iterations=iterations, ls_iterations=max(10, iterations))


def ranks(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(dim=-1).argsort(dim=-1).float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("carry", "climb"), required=True)
    parser.add_argument("--run", required=True, help="npz with the executed `actions`")
    parser.add_argument("--solver", choices=("mujoco", "steel"), default="steel")
    parser.add_argument("--steel-friction", choices=("point", "patches"), default="patches")
    parser.add_argument("--test", type=int, nargs="+", default=[4, 8, 12, 25, 50])
    parser.add_argument("--reference", type=int, default=200)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--std", type=float, default=0.05)
    args = parser.parse_args()

    task = {"carry": G1Carry, "climb": G1Climb}[args.task]
    base = dict(sim_dt=0.02 / args.substeps, substeps=args.substeps)
    actions = torch.as_tensor(np.load(args.run)["actions"], dtype=torch.float32)
    # Checkpoints recorded by the run's executor; replaying open loop would diverge.
    saved = torch.load(Path(args.run).with_suffix(".checkpoints.pt"), weights_only=False)
    saved = [entry for entry in saved if entry[0] + args.horizon <= len(actions)]
    starts = [entry[0] for entry in saved]
    checkpoints = [entry[1:] for entry in saved]
    device = checkpoints[0][0].device
    actions = actions.to(device)
    probe = StatelessEnvironment(task(solver=solver_config(args.solver, args.reference, args.steel_friction), **base))
    root_q = probe.scene.entities["robot"].root_q_indices[0]
    del probe

    # Draws: executed actions (row 0) plus knot noise, shared by all settings.
    generator = torch.Generator(device).manual_seed(0)
    knots = args.horizon // 5 + 1
    t = torch.arange(args.horizon, device=device, dtype=torch.float32) / 5
    lo = t.floor().long().clamp(max=knots - 2)
    w = (t - lo)[:, None]
    noise = args.std * torch.randn(len(starts), args.draws, knots, actions.shape[1], device=device, generator=generator)
    noise[:, 0] = 0
    noise = noise[:, :, lo] * (1 - w) + noise[:, :, lo + 1] * w  # [starts, draws, horizon, nu]

    def evaluate(iterations: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per start: costs [draws] and end pelvis positions [draws, 3]."""
        env = StatelessEnvironment(
            task(num_envs=args.draws, solver=solver_config(args.solver, iterations, args.steel_friction), **base), nan_guard=False
        )
        tile = torch.zeros(args.draws, dtype=torch.long, device=device)
        costs, pelvis = [], []
        for i, (start, (sim, mdp, out)) in enumerate(zip(starts, checkpoints)):
            sequence = actions[start : start + args.horizon][None] + noise[i]
            final_sim, _, rows = env.rollout_action_sequence(sim[tile], mdp[tile], sequence, initial_output=out[tile])
            reward = sum(value.sum(-1) for value in rows["next", "reward"].values())
            cost = -reward.mean(-1)
            costs.append(torch.where(torch.isfinite(cost), cost, torch.inf))
            pelvis.append(final_sim["joint_q"].reshape(args.draws, -1)[:, root_q[:3]])  # worlds share one layout
        return torch.stack(costs), torch.stack(pelvis)

    reference_cost, reference_pelvis = evaluate(args.reference)
    print(f"{args.task} {args.solver} substeps={args.substeps}: {len(starts)} checkpoints x {args.draws} draws, "
          f"horizon {args.horizon}, reference {args.reference} iterations; reference cost "
          f"{reference_cost[:, 0].mean():.3f} (executed)")
    print(f"{'iters':>6} {'pelvis cm':>10} {'cost err':>9} {'rank':>6} {'top20':>6}")
    elite = int(0.2 * args.draws)
    for iterations in args.test:
        cost, pelvis = evaluate(iterations)
        pelvis_error = (pelvis[:, 0] - reference_pelvis[:, 0]).norm(dim=-1).mean()
        finite = torch.isfinite(cost) & torch.isfinite(reference_cost)
        cost_error = (cost - reference_cost).abs()[finite].mean()
        rank = torch.stack([
            torch.corrcoef(torch.stack([ranks(c), ranks(r)]))[0, 1] for c, r in zip(cost, reference_cost)
        ]).mean()
        best, reference_best = cost.argsort(-1)[:, :elite], reference_cost.argsort(-1)[:, :elite]
        overlap = np.mean([len(set(a.tolist()) & set(b.tolist())) / elite for a, b in zip(best, reference_best)])
        print(f"{iterations:>6} {100 * pelvis_error:>10.2f} {cost_error:>9.4f} {rank:>6.3f} {overlap:>6.2f}", flush=True)


if __name__ == "__main__":
    main()
