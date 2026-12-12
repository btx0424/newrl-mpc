"""G1 box climb with sampling MPC on NewRL, reporting robokit's pass check (03_g1_climb).

  .venv/bin/python scripts/climb.py --robot robokit    # robokit's stiff actuators
  .venv/bin/python scripts/climb.py --open-loop                     # replay reference joint targets
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from newrl.assets.robots.g1 import assetx_g1
from newrl.core.env import StatelessEnvironment
from newrl_mpc.planner import SamplingMPC, SamplingMPCConfig
from newrl_mpc.recording import TrajectoryRecorder, record_entities
from newrl_mpc.solvers import CONTROL_DT, add_solver_arguments, describe, environment_configs
from newrl_mpc.tasks import CLIMB_REFERENCE, G1Climb, g1_robokit_gains, load_reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default=str(CLIMB_REFERENCE))
    parser.add_argument("--open-loop", action="store_true")
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=None, help="limit the executed motion")
    parser.add_argument("--robot", choices=("mjlab", "robokit"), default="mjlab")
    parser.add_argument("--torque-std", type=float, default=None, help="knot noise floor in N m (/ stiffness)")
    parser.add_argument("--relative-stop", type=float, default=None)
    parser.add_argument("--min-iterations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="save executor checkpoints every N steps next to --output (0: none)")
    parser.add_argument("--output", default="outputs/climb_rollout.npz")
    parser.add_argument("--record-plans", action="store_true",
                        help="save executed states and each plan's expected trajectory for scripts/view.py")
    add_solver_arguments(parser)
    args = parser.parse_args()

    control_dt = CONTROL_DT
    env_config, planner_config = environment_configs(
        args, G1Climb(args.reference, robots={"robot": g1_robokit_gains if args.robot == "robokit" else assetx_g1})
    )
    stop = {} if args.relative_stop is None else dict(min_improvement=args.relative_stop, relative_improvement=True)
    config = SamplingMPCConfig(
        num_samples=args.samples, max_iterations=args.iterations, torque_std=args.torque_std,
        min_iterations=args.min_iterations, seed=args.seed, **stop,
    )
    data = load_reference(args.reference)
    num_frames = int(data["num_frames"])
    steps = num_frames - 1 if args.seconds is None else min(num_frames - 1, round(args.seconds / control_dt))
    if not args.open_loop:
        steps = steps // config.ctrl_steps * config.ctrl_steps

    build = time.perf_counter()
    if args.open_loop:
        mpc, executor = None, StatelessEnvironment(env_config)
    else:
        mpc = SamplingMPC(config, env_config, planner_config=planner_config,
                          record_entities=record_entities(env_config) if args.record_plans else ())
        executor = mpc.executor
    robot = executor.scene.entities["robot"]
    sim, mdp, output = executor.reset()
    torch.cuda.synchronize()
    print(f"built in {time.perf_counter() - build:.0f} s; {steps} control steps ({steps * control_dt:.1f} s)")
    print(f"executor: {describe(env_config)}" + ("" if mpc is None else f"; planner: {describe(planner_config)}"))

    def record(sim_state: TensorDict) -> np.ndarray:
        root = sim_state["joint_q"].reshape(-1)[robot.root_q_indices[0]]
        return root.cpu().numpy()

    channel_joints = None
    if args.open_loop:
        joints = [label.rsplit("/", 1)[-1] for label in robot.joint_names]
        channel_joints = [joints.index(c.joint) for c in executor.scene.actions.channels]
        nominal = executor.scene.robots["robot"].default_position[0, channel_joints]

    executed, checkpoints = [], []
    recorder = TrajectoryRecorder("climb", args.reference) if args.record_plans and mpc is not None else None
    if recorder is not None:
        recorder.step(sim)
    rows, plans, start, plan_time = [record(sim)], [], time.perf_counter(), 0.0
    t = 0
    while t < steps:
        if mpc is None:
            frame = executor.mdp.reference_frames(mdp["motion_t"].squeeze(-1))["joint_pos"]
            actions = (frame[:, channel_joints] - nominal)[:, None]
        else:
            tick = time.perf_counter()
            actions, infos = mpc.plan(sim, mdp, output)
            torch.cuda.synchronize()
            plan_time += time.perf_counter() - tick
            plans.append(infos[0])
            if recorder is not None:
                recorder.plan(t, mpc)
        for k in range(min(actions.shape[1], steps - t)):
            if args.checkpoint_every and t % args.checkpoint_every == 0:
                checkpoints.append((t, sim.clone(), mdp.clone(), output.clone()))
            sim, mdp, output = executor.step(sim, mdp, TensorDict({"action": actions[:, k]}, batch_size=[1]))
            executed.append(actions[0, k].cpu().numpy())
            if recorder is not None:
                recorder.step(sim)
            rows.append(record(sim))
            t += 1
        if mpc is not None and t % 50 == 0:
            info = plans[-1]
            print(f"  t={t * control_dt:4.1f} s  pelvis z {rows[-1][2]:.2f} m  cost {info['plan_cost']:.3f}  "
                  f"iters {info['iterations']:2d}  {plan_time / len(plans):.2f} s/plan", flush=True)
    elapsed = time.perf_counter() - start

    sim_rows = np.stack(rows)  # [steps + 1, 7]: pelvis XYZ + XYZW
    ref = data["root_pose"][: len(sim_rows)]
    position = np.linalg.norm(sim_rows[:, :3] - ref[:, :3], axis=1).mean()
    rotation = (2 * np.arccos(np.clip(np.abs(np.sum(sim_rows[:, 3:] * ref[:, 3:], 1)), 0, 1))).mean()
    lowest, final = sim_rows[:, 2].min(), sim_rows[-1, 2]
    ok = position <= 0.1 and rotation <= 0.5 and lowest >= 0.5 and final >= ref[-1, 2] - 0.1
    print(
        f"G1: pelvis error {100 * position:.1f} cm, {rotation:.2f} rad mean; lowest pelvis {lowest:.2f} m, "
        f"final {final:.2f} m (reference {ref[-1, 2]:.2f}): {'pass' if ok else 'FAIL'}"
    )
    if mpc is not None:
        iters = np.mean([p["iterations"] for p in plans])
        print(f"planned {len(plans)} times, {iters:.1f} iterations/plan, {plan_time / len(plans):.2f} s/plan")
    print(f"ran in {elapsed:.0f} s for {steps * control_dt:.1f} s of motion")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if recorder is not None:
        print(f"recorded plans to {recorder.save(args.output)}; view with scripts/view.py")
    if checkpoints:
        torch.save(checkpoints, Path(args.output).with_suffix(".checkpoints.pt"))
    np.savez(args.output, root_pose=sim_rows, plans=np.array([list(p.values()) for p in plans]), actions=np.stack(executed))


if __name__ == "__main__":
    main()
