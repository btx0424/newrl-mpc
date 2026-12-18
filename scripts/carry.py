"""G1 box carry with sampling MPC on NewRL, reporting robokit's pass check.

  .venv/bin/python scripts/carry.py                 # closed-loop MPC over the clip
  .venv/bin/python scripts/carry.py --open-loop     # replay reference joint targets, no planning
  .venv/bin/python scripts/carry.py --seconds 1 --samples 256   # quick smoke run
"""

import argparse
import re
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
from newrl_mpc.tasks import REFERENCE, G1Carry, g1_robokit_gains, load_reference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default=str(REFERENCE))
    parser.add_argument("--open-loop", action="store_true")
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=None, help="limit the executed motion")
    parser.add_argument("--robot", choices=("mjlab", "robokit"), default="mjlab",
                        help="G1 actuator gains: mjlab motors, or robokit's kp=500/armature=1 scene")
    parser.add_argument("--feedforward", choices=("none", "arms", "upper", "legs", "limbs", "stance"), default="legs",
                        help="add holding torque / stiffness to reference targets: arms (+ waist) without ground "
                             "contact, or legs / all joints with stance-foot support")
    parser.add_argument("--torque-std", type=float, default=1.5, help="knot noise floor in N m (/ stiffness)")
    parser.add_argument("--relative-stop", type=float, default=0.01,
                        help="stop when the best draw improves the plan by less than this fraction of its cost")
    parser.add_argument("--min-iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=25,
                        help="save executor checkpoints every N steps next to --output (0: none)")
    parser.add_argument("--output", default="outputs/carry_rollout.npz")
    parser.add_argument("--record-plans", action="store_true",
                        help="save executed states and each plan's expected trajectory for scripts/view.py")
    add_solver_arguments(parser)
    args = parser.parse_args()

    control_dt = CONTROL_DT
    env_config, planner_config = environment_configs(
        args, G1Carry(args.reference, robots={"robot": g1_robokit_gains if args.robot == "robokit" else assetx_g1})
    )
    stop = {} if args.relative_stop is None else dict(min_improvement=args.relative_stop, relative_improvement=True)
    config = SamplingMPCConfig(
        num_samples=args.samples, max_iterations=args.iterations, torque_std=args.torque_std,
        min_iterations=args.min_iterations, seed=args.seed, **stop,
    )
    feedforward = None
    if args.feedforward != "none":
        ff = np.load(Path(args.reference).with_name("g1_carry_feedforward.npz"))
        arms, legs = r".*_(shoulder|elbow|wrist)_.*", r".*_(hip|knee|ankle)_.*"
        pattern, key = {
            "arms": (arms, "torque"),
            "upper": (arms + "|waist_.*", "torque"),
            "legs": (legs, "stance_torque"),
            "limbs": (legs + "|" + arms, "stance_torque"),
            "stance": (".*", "stance_torque"),
        }[args.feedforward]
        feedforward = {
            str(name): ff[key][:, i] for i, name in enumerate(ff["joint_names"]) if re.fullmatch(pattern, str(name))
        }
    data = load_reference(args.reference)
    num_frames = int(data["num_frames"])
    steps = num_frames - 1 if args.seconds is None else min(num_frames - 1, round(args.seconds / control_dt))
    if not args.open_loop:
        steps = steps // config.ctrl_steps * config.ctrl_steps

    build = time.perf_counter()
    if args.open_loop:
        mpc, executor = None, StatelessEnvironment(env_config)
    else:
        mpc = SamplingMPC(config, env_config, feedforward=feedforward, planner_config=planner_config,
                          record_entities=record_entities(env_config) if args.record_plans else ())
        executor = mpc.executor
    robot, box = executor.scene.entities["robot"], executor.scene.entities["box"]
    sim, mdp, output = executor.reset()
    torch.cuda.synchronize()
    print(f"built in {time.perf_counter() - build:.0f} s; {steps} control steps ({steps * control_dt:.1f} s)")
    print(f"executor: {describe(env_config)}" + ("" if mpc is None else f"; planner: {describe(planner_config)}"))

    def poses(sim_state: TensorDict) -> np.ndarray:
        q = sim_state["joint_q"].reshape(-1)
        return torch.cat([q[robot.root_q_indices[0]], q[box.root_q_indices[0]]]).cpu().numpy()

    channel_joints = None
    if args.open_loop:
        joints = [label.rsplit("/", 1)[-1] for label in robot.joint_names]
        channel_joints = [joints.index(c.joint) for c in executor.scene.actions.channels]
        nominal = executor.scene.robots["robot"].default_position[0, channel_joints]

    executed, checkpoints = [], []
    recorder = TrajectoryRecorder("carry", args.reference) if args.record_plans and mpc is not None else None
    if recorder is not None:
        recorder.step(sim)
    rows, plans, start, plan_time = [poses(sim)], [], time.perf_counter(), 0.0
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
            rows.append(poses(sim))
            t += 1
        if mpc is not None and t % 50 == 0:
            info = plans[-1]
            print(f"  t={t * control_dt:4.1f} s  cost {info['plan_cost']:.3f}  iters {info['iterations']:2d}  "
                  f"{plan_time / len(plans):.2f} s/plan")
    elapsed = time.perf_counter() - start

    sim_rows = np.stack(rows)  # [steps + 1, 14]: root pose, box pose (XYZ + XYZW)
    ref_root, ref_box = data["root_pose"][: len(sim_rows)], data["box_pose"][: len(sim_rows)]
    pelvis = np.linalg.norm(sim_rows[:, :3] - ref_root[:, :3], axis=1).mean()
    box_error = np.linalg.norm(sim_rows[:, 7:10] - ref_box[:, :3], axis=1).mean()
    goal = np.linalg.norm(sim_rows[-1, 7:10] - data["box_pose"][num_frames - 1, :3])
    lowest, lift = sim_rows[:, 2].min(), sim_rows[:, 9].max() - sim_rows[0, 9]
    ok = pelvis <= 0.1 and lowest >= ref_root[:, 2].min() - 0.1 and goal <= 0.1
    print(
        f"G1: pelvis error {100 * pelvis:.1f} cm mean, lowest pelvis {lowest:.2f} m; box error {100 * box_error:.1f} cm "
        f"mean, lifted {100 * lift:.0f} cm, {100 * goal:.1f} cm from its goal: {'pass' if ok else 'FAIL'}"
    )
    if mpc is not None:
        iterations = np.mean([p["iterations"] for p in plans])
        print(f"planned {len(plans)} times, {iterations:.1f} iterations/plan, {plan_time / len(plans):.2f} s/plan")
    print(f"ran in {elapsed:.0f} s for {steps * control_dt:.1f} s of motion")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if recorder is not None:
        print(f"recorded plans to {recorder.save(args.output)}; view with scripts/view.py")
    if checkpoints:
        torch.save(checkpoints, Path(args.output).with_suffix(".checkpoints.pt"))
    np.savez(args.output, poses=sim_rows, plans=np.array([list(p.values()) for p in plans]), actions=np.stack(executed))


if __name__ == "__main__":
    main()
