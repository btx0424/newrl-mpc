"""Go2 jumps with sampling MPC on NewRL, reporting robokit's landing check (12_go2_jump).

  .venv/bin/python scripts/make_go2_schedule.py          # once: data/go2_jump_schedule.npz
  .venv/bin/python scripts/jump.py                       # closed-loop MPC over the 8 s schedule
  .venv/bin/python scripts/jump.py --seconds 2           # quick smoke run
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from newrl.core.env import StatelessEnvironment
from newrl.projects import load_projects
from newrl_mpc.planner import SamplingMPC, SamplingMPCConfig
from newrl_mpc.recording import TrajectoryRecorder
from newrl_mpc.tasks import JUMP_SCHEDULE, Go2Jump, foot_sites, load_reference

DT = 0.02
STAGE = 50  # steps per jump, as in the schedule
FOOT_RADIUS = 0.033
PASS_SCORE, PASS_UPRIGHT = 0.99, 0.3
# Robokit's position-servo ranges per joint, first match wins: the target clamp of the plans.
TARGET_LIMITS = {
    ".*_hip_joint": (-0.5, 0.5),
    "R[LR]_thigh_joint": (0.4, 1.4),
    ".*_thigh_joint": (0.4, 2.0),
    ".*_calf_joint": (-2.3, -1.3),
}


def landing_check(base: np.ndarray, feet: np.ndarray, circles: np.ndarray, previous: np.ndarray,
                  has_previous: np.ndarray) -> tuple[float, float, float]:
    """Robokit's score: per landing, the worst step of its window scores 0.1 per foot down inside its circle.

    `base` [K, 7] executed base poses (XYZ + XYZW), `feet` [K, 4, 3] foot sphere centres, and
    the schedule's per-step circles; returns (score, worst upright cosine, base distance travelled).
    """
    k = np.arange(len(feet))
    stage = np.minimum(k // STAGE, 4)
    down = feet[..., 2] <= FOOT_RADIUS + 0.001
    now = np.sum((feet[..., :2] - circles[k]) ** 2, -1) <= 0.1**2  # circles[k]: this step's stage, [K, 4, 2]
    before = (np.sum((feet[..., :2] - previous[k]) ** 2, -1) <= 0.1**2) & (has_previous[k] > 0.5)
    reward = 0.1 * np.sum(down & now, 1) - 0.1 * (np.sum(down & ~now, 1) - np.sum(down & before, 1))
    since = k % STAGE
    window = (since >= STAGE // 2) & ((since < STAGE * 9 // 10) | (stage == 4))
    score = np.mean([reward[window & (stage == j)].min() / 0.4 for j in range(1, 5)])
    x, y = base[:, 3], base[:, 4]
    upright = float((1 - 2 * (x * x + y * y)).min())  # z-component of the body's up axis
    return float(score), upright, float(base[-1, 0] - base[0, 0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default=str(JUMP_SCHEDULE))
    parser.add_argument("--samples", type=int, default=1229)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--solver-iterations", type=int, nargs=2, default=(2, 5), metavar=("ITERS", "LS"))
    parser.add_argument("--planner-solver-iterations", type=int, nargs=2, default=None, metavar=("ITERS", "LS"))
    parser.add_argument("--seconds", type=float, default=None, help="limit the executed motion")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torso-cost", choices=("squared", "norm"), default="norm",
                        help="squared: robokit's SensorTask sum; norm: the norm of the torso error (default; "
                             "scored better over six seeds)")
    parser.add_argument("--interpolation", choices=("linear", "quadratic"), default="linear",
                        help="quadratic: robokit's spline through the knots")
    parser.add_argument("--record-plans", action="store_true")
    parser.add_argument("--output", default="outputs/jump_rollout.npz")
    args = parser.parse_args()
    load_projects()  # registers the Go2 asset recipe and robot

    base_config = Go2Jump(args.reference, torso_squared=args.torso_cost == "squared")

    def with_iterations(iterations: tuple[int, int]):
        solver = replace(base_config.solver, iterations=iterations[0], ls_iterations=iterations[1])
        return replace(base_config, solver=solver)

    env_config = with_iterations(tuple(args.solver_iterations))
    planner_config = with_iterations(tuple(args.planner_solver_iterations or args.solver_iterations))
    config = SamplingMPCConfig(
        num_samples=args.samples, horizon_steps=20, node_steps=4, ctrl_steps=1,
        max_iterations=args.iterations, min_improvement=-float("inf"),  # run every iteration, as robokit's
        ctrl_std_range=0.9**4, std_growth=0.9**-4, noise_decay=0.5, min_std=1e-6, elite_ratio=0.02,
        interpolation=args.interpolation,
        seed=args.seed,
    )
    data = load_reference(args.reference)
    steps = int(data["num_frames"]) if args.seconds is None else min(int(data["num_frames"]), round(args.seconds / DT))

    build = time.perf_counter()
    mpc = SamplingMPC(
        config, env_config, planner_config=planner_config, target_limits=TARGET_LIMITS,
        record_entities=("robot",) if args.record_plans else (),
    )
    executor = mpc.executor
    robot = executor.scene.entities["robot"]
    body_names = ["base", *[str(b) for b in data["site_bodies"]]]
    indices, _ = robot.find_bodies(body_names, preserve_order=True)
    offsets = torch.as_tensor(data["site_offsets"], device=executor.device)
    sim, mdp, output = executor.reset()
    torch.cuda.synchronize()
    print(f"built in {time.perf_counter() - build:.0f} s; {steps} control steps ({steps * DT:.1f} s)")

    def sample(output) -> tuple[np.ndarray, np.ndarray]:
        poses = output["physical_state", "robot", "body_pose_w"][0][indices]  # [1 + 4, 7]
        return poses[0].cpu().numpy(), foot_sites(poses[1:], offsets).cpu().numpy()

    recorder = TrajectoryRecorder("go2jump", args.reference) if args.record_plans else None
    if recorder is not None:
        recorder.step(sim)
    base, feet = [], []
    b, f = sample(output)
    base.append(b)
    feet.append(f)
    plans, start, plan_time = [], time.perf_counter(), 0.0
    for t in range(steps):
        tick = time.perf_counter()
        actions, infos = mpc.plan(sim, mdp, output)
        torch.cuda.synchronize()
        plan_time += time.perf_counter() - tick
        plans.append(infos[0])
        if recorder is not None:
            recorder.plan(t, mpc)
        sim, mdp, output = executor.step(sim, mdp, TensorDict({"action": actions[:, 0]}, batch_size=[1]))
        if recorder is not None:
            recorder.step(sim)
        b, f = sample(output)
        base.append(b)
        feet.append(f)
        if (t + 1) % 50 == 0:
            info = plans[-1]
            print(f"  t={(t + 1) * DT:4.1f} s  cost {info['plan_cost']:.3f}  "
                  f"{plan_time / len(plans):.2f} s/plan", flush=True)
    elapsed = time.perf_counter() - start

    base, feet = np.stack(base), np.stack(feet)
    if steps < int(data["num_frames"]):
        print(f"partial run ({steps * DT:.1f} s of {data['num_frames'] * DT:.0f} s): robokit's check needs every landing")
    else:
        score, upright, travelled = landing_check(
            base, feet, data["circles"][: len(feet)], data["previous_circles"][: len(feet)],
            data["has_previous"][: len(feet)],
        )
        passed = score >= PASS_SCORE and upright > PASS_UPRIGHT
        print(f"jumps: {'pass' if passed else 'FAIL'}, landing score {score:.2f} of 1, torso tilt at most "
              f"{np.degrees(np.arccos(np.clip(upright, -1, 1))):.0f} deg, travelled {travelled:.2f} m")
    print(f"planned {len(plans)} times, {plan_time / len(plans):.2f} s/plan; ran in {elapsed:.0f} s "
          f"(built in {time.perf_counter() - build - elapsed:.0f} s before)")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, base_pose=base, feet=feet, plans=np.array([list(p.values()) for p in plans]))
    if recorder is not None:
        print(f"recorded plans to {recorder.save(args.output)}")


if __name__ == "__main__":
    main()
