"""Stand a toppled cone or tire back up by planning a frozen controller's commands.

Writes, under ``--out/<task>_seed<seed>/``:

* ``results.json``: the run's summary and per-step series (upright error,
  gripper distance, commands, contacts) and the planner's stage timings;
* ``run.mp4`` and ``strip.jpg``, the video and five frames from it;
* ``paths.svg``: base and object paths with every plan's predicted object path.

    python scripts/plan_upright.py CHECKPOINT --task cone [--steps 750] [--seed 0]
"""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from newrl.algos.common.replay import (
    ReplayBuffer, compact_observations, rollout_row,
)
from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.core.env import StatefulEnvironment
from newrl.tasks.manipulation.upright import axis_height, upright_error
from newrl.sensors import ContactSensorConfig
from newrl.tasks.upright import SpotArmConeUpright, SpotArmTireUpright
from newrl.utils.math import quat_rotate
from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.command_planner import CommandMPC, CommandMPCConfig, format_timings
from newrl_mpc.overlay import write_path_svg
from newrl_mpc.report import frame_strip, write_results
from newrl_mpc.spot import spot_channels

TASKS = {"cone": SpotArmConeUpright, "tire": SpotArmTireUpright}
SOLVED = 0.1
"""SUMO's success tolerance on the upright error."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument("--passes", type=int, default=1, help="refinement passes per plan")
    parser.add_argument("--horizon-steps", type=int, default=100, help="planning horizon in control steps (2 s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--velocity-rate-cost", type=float, default=0.3)
    parser.add_argument("--arm-std", type=float, default=0.1)
    parser.add_argument("--arm-rate-cost", type=float, default=1.0)
    parser.add_argument("--proximity-weight", type=float, default=None,
                        help="override the gripper proximity term's weight (cost at its 3 m cap)")
    parser.add_argument("--viewer", choices=("none", "mp4"), default="mp4")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--save-transitions", action="store_true",
                        help="write a NewRL rollout archive of the executed transitions")
    parser.add_argument("--cameras", choices=("none", "rgb", "depth", "rgbd"), default="none",
                        help="mount head and wrist cameras and record their frames")
    parser.add_argument("--out", default="recordings/upright")
    args = parser.parse_args()
    out = Path(args.out) / f"{args.task}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    outputs = {"none": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[args.cameras]
    task = TASKS[args.task](history=4, episode_steps=args.steps + 1, cameras=outputs)
    task.mdp.seed = args.seed
    task.num_envs = 1
    # Which links touch the object. Sensor history is part of the simulator
    # checkpoint, so the planner's model carries the same sensor.
    task = replace(task, sensors={
        **task.sensors, "object_touch": ContactSensorConfig("robot", ".*", counterpart="object"),
    })
    if args.proximity_weight is not None:
        goal = task.mdp.rewards["goal"]
        terms = dict(goal.terms)
        terms["gripper_proximity"] = replace(terms["gripper_proximity"], weight=args.proximity_weight)
        task.mdp.rewards["goal"] = replace(goal, terms=terms)
    task.output_physical_fields = (
        *task.output_physical_fields,
        ("robot", "body_pose_w"), ("object", "body_pose_w"), ("object_touch", "loaded"),
    )
    executor = StatefulEnvironment(task)
    frames = CameraRecorder(executor, out, args.steps) if outputs else None
    replay = ReplayBuffer(
        args.steps, executor.num_envs, "cpu", compact=compact_observations(executor),
    ) if args.save_transitions else None
    controller = load_controller(args.checkpoint, executor)
    robot = executor.scene.entities["robot"]
    (base_body,), _ = robot.find_bodies(task.mdp.root_body)
    (gripper_body,), _ = robot.find_bodies("arm_link_fngr")
    object_body = executor.scene.entities["object"].root_body_index(executor.model)
    link_names = [name.rsplit("/", 1)[-1] for name in robot.body_names]
    mdp = task.mdp
    grip_point = dict(mdp.rewards["goal"].terms)["gripper_proximity"].point

    config = CommandMPCConfig(
        num_samples=args.draws + 1,
        horizon_steps=args.horizon_steps,
        max_iterations=args.passes,
        node_steps=10,
        ctrl_steps=10,
        path_entity="object",
        record_predicted_path=True,
        profile=not args.no_profile,
        profile_environment=not args.no_profile,
        seed=args.seed,
    )
    channels = spot_channels(
        velocity_rate_cost=args.velocity_rate_cost,
        arm_std=args.arm_std, arm_rate_cost=args.arm_rate_cost,
    )
    planner = CommandMPC(config, task, args.checkpoint, channels)

    viewer = None
    if args.viewer == "mp4":
        viewer = Mp4ViewerConfig(path=str(out / "run.mp4")).build(executor)
        viewer.set_model(executor.model)
        viewer.set_world_offsets(viewer_world_offsets(executor.config.terrain, 1))

    def record(step: int) -> None:
        if viewer is not None:
            viewer.begin_frame(step * executor.control_dt)
            viewer.log_state(executor.state)
            viewer.end_frame()

    def measure() -> dict:
        state = output["physical_state"]
        base = state["robot", "body_pose_w"][0, base_body]
        gripper = state["robot", "body_pose_w"][0, gripper_body]
        obj = state["object", "body_pose_w"][0, object_body]
        point = obj[:3] + quat_rotate(obj[3:7], obj.new_tensor(grip_point))
        error = upright_error(axis_height(obj[3:7], mdp.upright_axis), mdp.upright)
        return {
            "upright_error": float(error),
            "gripper_distance": float((point - gripper[:3]).norm()),
            "object": [float(v) for v in obj[:3]],
            "base": [float(v) for v in base[:3]],
        }

    output = executor.reset()
    carry = learner_reset(controller, output)
    record(0)
    series = [{"t": 0.0, **measure()}]
    print(f"{args.task}: upright error {series[0]['upright_error']:.2f}, "
          f"gripper {series[0]['gripper_distance']:.2f} m away; {args.draws} draws")

    predicted, touches, commands, ended = [], None, None, None
    steps = 0
    try:
        for step in range(args.steps):
            if frames is not None:
                frames.record(output, step)
            steps = step + 1
            if step % config.ctrl_steps == 0:
                sim, checkpoint = executor.snapshot()
                commands, _ = planner.plan(sim, checkpoint, output)
                if planner.predicted is not None:
                    predicted.append([(float(x), float(y)) for x, y in planner.predicted])
            command = commands[step % config.ctrl_steps]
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
            touched = output["physical_state", "object_touch", "loaded"][0]
            touches = touched.long() if touches is None else touches + touched.long()
            series.append({
                "t": (step + 1) * executor.control_dt,
                **measure(),
                "velocity_command": [float(v) for v in command[:3]],
                "arm_command": [float(v) for v in command[3:]],
                "touching": [link_names[i] for i in touched.nonzero().flatten().tolist()],
            })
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

    steps = len(series) - 1
    solved_at = next((row["t"] for row in series if row["upright_error"] <= SOLVED), None)
    final = series[-1]
    contact = {
        link_names[i]: int(count) / steps
        for i, count in enumerate(touches.tolist()) if count
    } if touches is not None else {}
    timings = planner.timings()
    results = {
        "task": task.name,
        "seed": args.seed,
        "checkpoint": Path(args.checkpoint).name,
        "planner": {
            "draws": args.draws, "horizon_steps": args.horizon_steps,
            "iterations": config.max_iterations, "arm_std": args.arm_std,
            "arm_rate_cost": args.arm_rate_cost, "proximity_weight": args.proximity_weight, "velocity_rate_cost": args.velocity_rate_cost,
        },
        "summary": {
            "steps": steps,
            "seconds": steps * executor.control_dt,
            "ended": ended,
            "solved": final["upright_error"] <= SOLVED,
            "first_solved_s": solved_at,
            "initial_error": series[0]["upright_error"],
            "final_error": final["upright_error"],
            "min_gripper_distance": min(row["gripper_distance"] for row in series),
            "contact_share": dict(sorted(contact.items(), key=lambda kv: -kv[1])),
        },
        "timings_ms_per_plan": {
            name: {"gpu": gpu, "cpu": cpu, "calls": calls} for name, (gpu, cpu, calls) in timings.items()
        },
        "series": series,
    }
    write_results(out / "results.json", results)
    write_path_svg(
        out / "paths.svg",
        traces={"base": [tuple(r["base"][:2]) for r in series],
                "object": [tuple(r["object"][:2]) for r in series]},
        predicted=predicted,
    )
    if viewer is not None:
        frame_strip(out / "run.mp4", out / "strip.jpg")
    summary = results["summary"]
    touching = ", ".join(f"{k} {v:.0%}" for k, v in list(summary["contact_share"].items())[:4]) or "none"
    print(f"upright error {summary['initial_error']:.2f} -> {summary['final_error']:.2f}"
          f"   solved {summary['solved']} (first at {solved_at})   ended {ended}")
    print(f"closest gripper approach {summary['min_gripper_distance']:.2f} m   contact: {touching}")
    print(format_timings(timings))
    print(f"results: {out}/")


if __name__ == "__main__":
    main()
