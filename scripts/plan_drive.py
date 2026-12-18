"""Plan base velocity commands for a frozen controller, and record the result.

Writes two artifacts and prints their paths:

* a USD animation of the executed run, to scrub in usdview, Blender or
  Omniverse;
* an SVG overlaying every plan's predicted base path on the executed one,
  which separates a bad plan from a good plan the controller failed to follow.

    python scripts/plan_drive.py CHECKPOINT [--steps 300] [--draws 48] [--seed 0]
"""

import argparse
from pathlib import Path

import torch

from newrl.algos.common.replay import (
    ReplayBuffer, compact_observations, rollout_row,
)
from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.core.env import StatefulEnvironment
from newrl.tasks.manipulation.drive import target_offset
from newrl.tasks.drive import SpotArmDrive
from newrl.visualizations.configs import (
    BrowserViewerConfig, Mp4ViewerConfig, UsdViewerConfig, viewer_world_offsets,
)
from newrl.utils.status import viewer_url
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.command_planner import CommandMPC, CommandMPCConfig, format_timings
from newrl_mpc.overlay import write_path_svg
from newrl_mpc.spot import spot_channels



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--command-rate-cost", type=float, default=0.3)
    parser.add_argument("--no-profile", action="store_true",
                        help="skip stage timing; the plan wall time is still reported")
    parser.add_argument("--save-transitions", action="store_true",
                        help="write a NewRL rollout archive of the executed transitions")
    parser.add_argument("--cameras", choices=("none", "rgb", "depth", "rgbd"), default="none",
                        help="mount head and wrist cameras and record their frames")
    parser.add_argument("--out", default="recordings/plan_drive")
    parser.add_argument(
        "--viewer", choices=("none", "mp4", "browser", "usd"), default="mp4",
        help="mp4 renders headlessly to a video file; browser serves a live "
             "view; usd writes a scene file, which needs usdview or Blender",
    )
    args = parser.parse_args()

    outputs = {"none": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[args.cameras]
    task = SpotArmDrive(history=4, episode_steps=args.steps + 1, cameras=outputs)
    task.mdp.seed = args.seed
    task.num_envs = 1
    # The planner reads the base pose out of its rollouts to predict a path.
    task.output_physical_fields = (*task.output_physical_fields, ("robot", "body_pose_w"))
    executor = StatefulEnvironment(task)
    controller = load_controller(args.checkpoint, executor)
    frames = CameraRecorder(executor, Path(f"{args.out}_seed{args.seed}"), args.steps) if outputs else None
    replay = ReplayBuffer(
        args.steps, executor.num_envs, "cpu", compact=compact_observations(executor),
    ) if args.save_transitions else None
    (root,), _ = executor.scene.entities["robot"].find_bodies(task.mdp.root_body)

    config = CommandMPCConfig(
        num_samples=args.draws + 1,
        horizon_steps=50,
        node_steps=10,
        ctrl_steps=10,
        record_predicted_path=True,
        profile=not args.no_profile,
        profile_environment=not args.no_profile,
        seed=args.seed,
    )
    channels = spot_channels(velocity_rate_cost=args.command_rate_cost, arm=False)
    planner = CommandMPC(config, task, args.checkpoint, channels)

    viewer = None
    if args.viewer != "none":
        stem = f"{args.out}_seed{args.seed}"
        viewer_config = {
            "mp4": lambda: Mp4ViewerConfig(path=f"{stem}.mp4"),
            "browser": lambda: BrowserViewerConfig(task_visualizations=False),
            "usd": lambda: UsdViewerConfig(path=f"{stem}.usd"),
        }[args.viewer]()
        viewer = viewer_config.build(executor)
        viewer.set_model(executor.model)
        viewer.set_world_offsets(
            viewer_world_offsets(executor.config.terrain, executor.num_envs)
        )
        url = viewer_url(viewer)
        if url is not None:
            print(f"Open {url} to watch; the viewer records mp4 itself.", flush=True)

    def record(step: int) -> None:
        if viewer is not None:
            viewer.begin_frame(step * executor.control_dt)
            viewer.log_state(executor.state)
            viewer.end_frame()

    def base_xy() -> tuple[float, float]:
        pose = output["physical_state", "robot", "body_pose_w"][0, root, :2]
        return float(pose[0]), float(pose[1])

    output = executor.reset()
    carry = learner_reset(controller, output)
    target = tuple(float(v) for v in executor.mdp_state["target_xy"][0])
    start = float(target_offset(output["physical_state"], executor.mdp_state, "robot", root).norm())
    print(f"target {start:.2f} m away at {target[0]:.2f},{target[1]:.2f}; {args.draws} draws")
    record(0)

    actual, predicted = [base_xy()], []
    commands, plans = None, 0
    steps = 0
    try:
        for step in range(args.steps):
            if frames is not None:
                frames.record(output, step)
            steps = step + 1
            if step % config.ctrl_steps == 0:
                sim, mdp = executor.snapshot()
                commands, info = planner.plan(sim, mdp, output)
                plans += 1
                if planner.predicted is not None:
                    predicted.append([(float(x), float(y)) for x, y in planner.predicted])
            row = planner.apply_command(carry.clone(), commands[step % config.ctrl_steps][None])
            decision = controller.act(row, deterministic=True)
            previous = output.select("observation", "mdp_state").clone()
            output = executor.step_(decision)["next"]
            if replay is not None:
                collected = rollout_row(previous, decision, output)
                if replay.storage is None:
                    replay.build(collected)
                replay.add(collected)
            carry = output.select(*carry.keys())
            actual.append(base_xy())
            record(step + 1)
            if bool(output["done"].any()):
                print(f"ended at step {step}: terminated={bool(output['terminated'].any())}")
                break
    finally:
        if viewer is not None:
            viewer.close()
        if frames is not None:
            frames.close(steps)
        if replay is not None and replay.filled:
            metadata = replay.save(f"{args.out}_seed{args.seed}.pt")
            print(f"transitions: {args.out}_seed{args.seed}.pt ({metadata['steps']} steps)")

    final = float(target_offset(output["physical_state"], executor.mdp_state, "robot", root).norm())
    svg = write_path_svg(
        f"{args.out}_seed{args.seed}.svg",
        traces={"base": actual}, predicted=predicted, target=target,
    )
    print(f"start {start:.2f} m -> end {final:.2f} m   plans {plans}")
    # How far the plan's own prediction drifted from what happened over the
    # steps it was executed for: plan fidelity, which the overlay shows and
    # this measures.
    drift = [
        ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        for index, plan in enumerate(predicted)
        for (px, py), (ax, ay) in zip(
            plan[: config.ctrl_steps],
            actual[index * config.ctrl_steps + 1 : (index + 1) * config.ctrl_steps + 1],
        )
    ]
    if drift:
        print(f"predicted vs executed base position over each plan's own "
              f"{config.ctrl_steps} steps: mean {sum(drift) / len(drift) * 100:.1f} cm, "
              f"max {max(drift) * 100:.1f} cm")
    print(format_timings(planner.timings()))
    print(f"path overlay: {svg}")


if __name__ == "__main__":
    main()
