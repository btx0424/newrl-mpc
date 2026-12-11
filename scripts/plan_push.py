"""Move a passive object to a goal by planning base velocity commands for a frozen controller.

``--task push`` pushes a box; ``--task chair`` hooks a chair's rung and drags it.
Writes a video of the run and an SVG overlaying the base path, the object path and
every plan's predicted object path, which separates a bad plan from a good plan the
controller failed to follow.

    python scripts/plan_push.py CHECKPOINT [--task push|chair] [--steps 400] [--seed 0]
"""

import argparse
import math
from dataclasses import replace
from pathlib import Path

import torch

from newrl.algos.common.replay import (
    ReplayBuffer, compact_observations, rollout_row,
)
from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.env import StatefulEnvironment
from newrl.sensors import ContactSensorConfig
from newrl.tasks.drive import SpotArmChairDrag, SpotArmPush
from newrl.visualizations.configs import (
    BrowserViewerConfig, Mp4ViewerConfig, UsdViewerConfig, viewer_world_offsets,
)
from newrl.utils.status import viewer_url
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.command_planner import CommandMPC, CommandMPCConfig, format_timings
from newrl_mpc.overlay import write_path_svg
from newrl_mpc.spot import spot_channels


TASKS = {"push": (SpotArmPush, "box"), "chair": (SpotArmChairDrag, "chair")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", choices=sorted(TASKS), default="push")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--command-rate-cost", type=float, default=0.3)
    parser.add_argument("--arm-std", type=float, default=0.1)
    parser.add_argument("--arm-rate-cost", type=float, default=1.0)
    parser.add_argument("--fixed-arm", action="store_true",
                        help="hold the arm at its reach pose and plan walking only")
    parser.add_argument("--no-profile", action="store_true",
                        help="skip stage timing; the plan wall time is still reported")
    parser.add_argument("--save-transitions", action="store_true",
                        help="write a NewRL rollout archive of the executed transitions")
    parser.add_argument("--cameras", choices=("none", "rgb", "depth", "rgbd"), default="none",
                        help="mount head and wrist cameras and record their frames")
    parser.add_argument("--out", default="recordings/plan_push")
    parser.add_argument(
        "--viewer", choices=("none", "mp4", "browser", "usd"), default="mp4",
        help="mp4 renders headlessly to a video file; browser serves a live "
             "view; usd writes a scene file",
    )
    args = parser.parse_args()

    outputs = {"none": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[args.cameras]
    make_task, obj = TASKS[args.task]
    task = make_task(history=4, episode_steps=args.steps + 1, cameras=outputs)
    task.mdp.seed = args.seed
    task.num_envs = 1
    # The planner traces the box out of its rollouts; the script reads both
    # poses to measure what actually happened.
    task.output_physical_fields = (
        *task.output_physical_fields, ("robot", "body_pose_w"), (obj, "body_pose_w"),
    )
    # Which links touch the box. Sensor history is part of the simulator
    # checkpoint, so the planner's model carries the same sensor.
    executed = replace(task, sensors={
        **task.sensors, f"{obj}_touch": ContactSensorConfig("robot", ".*", counterpart=obj),
    })
    executed.output_physical_fields = (*task.output_physical_fields, (f"{obj}_touch", "loaded"))
    executor = StatefulEnvironment(executed)
    frames = CameraRecorder(executor, Path(f"{args.out}_seed{args.seed}"), args.steps) if outputs else None
    replay = ReplayBuffer(
        args.steps, executor.num_envs, "cpu", compact=compact_observations(executor),
    ) if args.save_transitions else None
    touch_names = [
        name.rsplit("/", 1)[-1]
        for name in executor.scene.entities["robot"].body_names
    ]
    controller = load_controller(args.checkpoint, executor)
    (base_body,), _ = executor.scene.entities["robot"].find_bodies(task.mdp.root_body)
    obj_body = executor.scene.entities[obj].root_body_index(executor.model)

    config = CommandMPCConfig(
        num_samples=args.draws + 1,
        horizon_steps=100,
        max_iterations=1,
        node_steps=10,
        ctrl_steps=10,
        path_entity=obj,
        record_predicted_path=True,
        profile=not args.no_profile,
        profile_environment=not args.no_profile,
        seed=args.seed,
    )
    channels = spot_channels(
        velocity_rate_cost=args.command_rate_cost, arm=not args.fixed_arm,
        arm_std=args.arm_std, arm_rate_cost=args.arm_rate_cost,
    )
    planner = CommandMPC(config, executed, args.checkpoint, channels)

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
            print(f"Open {url} to watch.", flush=True)

    def record(step: int) -> None:
        if viewer is not None:
            viewer.begin_frame(step * executor.control_dt)
            viewer.log_state(executor.state)
            viewer.end_frame()

    def xy(entity: str, body: int) -> tuple[float, float]:
        pose = output["physical_state", entity, "body_pose_w"][0, body, :2]
        return float(pose[0]), float(pose[1])

    def obj_error() -> float:
        position = output["physical_state", obj, "body_pose_w"][0, obj_body, :2]
        return float((executor.mdp_state["goal_xy"][0] - position).norm())

    output = executor.reset()
    carry = learner_reset(controller, output)
    goal = tuple(float(v) for v in executor.mdp_state["goal_xy"][0])
    start = obj_error()
    print(f"{obj} {start:.2f} m from its goal at {goal[0]:.2f},{goal[1]:.2f}; "
          f"{args.draws} draws")
    record(0)

    base_path, obj_path, predicted = [xy("robot", base_body)], [xy(obj, obj_body)], []
    commands, plans, touches, tilts = None, 0, None, [0.0]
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
            touched = output["physical_state", f"{obj}_touch", "loaded"][0]
            touches = touched.long() if touches is None else touches + touched.long()
            base_path.append(xy("robot", base_body))
            obj_path.append(xy(obj, obj_body))
            x, y = output["physical_state", obj, "body_pose_w"][0, obj_body, 3:5].tolist()
            # The object's own up axis against world up.
            tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))))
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

    svg = write_path_svg(
        f"{args.out}_seed{args.seed}.svg",
        traces={"base": base_path, obj: obj_path},
        predicted=predicted, target=goal,
    )
    moved = (
        (obj_path[-1][0] - obj_path[0][0]) ** 2 + (obj_path[-1][1] - obj_path[0][1]) ** 2
    ) ** 0.5
    print(f"{obj} to goal {start:.2f} m -> {obj_error():.2f} m   {obj} moved {moved:.2f} m   "
          f"plans {plans}")
    # How far each plan's predicted object path drifted from what happened over the
    # steps it was executed for: plan fidelity, which the overlay shows and this
    # measures. Contact makes this much harder to predict than free walking.
    drift = [
        ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
        for index, plan in enumerate(predicted)
        for (px, py), (ax, ay) in zip(
            plan[: config.ctrl_steps],
            obj_path[index * config.ctrl_steps + 1 : (index + 1) * config.ctrl_steps + 1],
        )
    ]
    if drift:
        print(f"predicted vs executed {obj} position over each plan's own "
              f"{config.ctrl_steps} steps: mean {sum(drift) / len(drift) * 100:.1f} cm, "
              f"max {max(drift) * 100:.1f} cm")
    if touches is not None:
        steps = len(obj_path) - 1
        share = {
            touch_names[index]: int(count) / steps
            for index, count in enumerate(touches.tolist()) if count
        }
        print(f"{obj} contact, share of steps: " + (", ".join(
            f"{name} {fraction:.0%}"
            for name, fraction in sorted(share.items(), key=lambda kv: -kv[1])
        ) or "none"))
    print(f"{obj} tilt: max {max(tilts):.0f} deg, at the end {tilts[-1]:.0f} deg")
    print(format_timings(planner.timings()))
    print(f"path overlay: {svg}")


if __name__ == "__main__":
    main()
