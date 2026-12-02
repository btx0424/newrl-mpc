"""Replay an MPC run in NewRL's browser viewer with the planner's expectations overlaid.

Record a run with --record-plans, then:

  .venv/bin/python scripts/view.py outputs/climb_rollout.trajectory.npz --lookahead 0.4

Each control step shows
  - the robot (and box): the executed state,
  - a cyan ghost: where the plan in force expected the robot (and box) to be,
    `--lookahead` seconds after this step (0: at this step; capped at its horizon),
  - cyan points: that plan's pelvis path over its whole horizon,
  - green points: the reference pelvis over the same window.
The browser timeline scrubs back and forth once the frames are published.
"""

import argparse
from dataclasses import replace
from time import sleep

import newton
import numpy as np
import torch
import warp as wp

from newrl.env import StatelessEnvironment
from newrl.utils.status import viewer_url
from newrl.visualizations.configs import BrowserViewerConfig
from newrl.visualizations.markers import Marker, RobotGhost
from newrl.visualizations.timeline import Timeline
from newrl_mpc.solvers import CONTROL_DT
from newrl_mpc.tasks import G1Carry, G1Climb, load_reference

PLAN_COLOR, REFERENCE_COLOR = 0x55DDEE, 0x88DD55


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", help="<output>.trajectory.npz written with --record-plans")
    parser.add_argument("--lookahead", type=float, default=0.0, help="seconds ahead of the executed step")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    data = np.load(args.trajectory)
    task, reference_path = str(data["task"]), str(data["reference"])
    env = StatelessEnvironment(replace({"carry": G1Carry, "climb": G1Climb}[task](reference_path), num_envs=1))
    model, state, device = env.model, env.state, env.device
    joint_q = torch.as_tensor(data["joint_q"], device=device)
    plan_steps = data["plan_steps"]
    planned = {key.split("/", 1)[1]: torch.as_tensor(data[key]) for key in data.files if key.startswith("planned/")}
    if not planned:
        raise ValueError("The trajectory file has no planned poses")
    horizon = next(iter(planned.values())).shape[1]
    lookahead = round(args.lookahead / CONTROL_DT)
    (pelvis,), _ = env.scene.entities["robot"].find_bodies("pelvis")
    reference = load_reference(reference_path)["root_pose"][:, :3]

    timeline = Timeline(len(joint_q) + 1, 512 * 1024**2, CONTROL_DT)
    viewer = BrowserViewerConfig(port=args.port, task_visualizations=False).build(env, timeline=timeline)
    viewer.set_model(model)
    viewer.set_world_offsets((0.0, 0.0, 0.0))
    for entity in planned:
        viewer.add_ghost(RobotGhost(f"Plan: {entity}", entity, color=PLAN_COLOR),
                         env.scene.entities[entity].body_indices[0].tolist())
    viewer.add_marker(Marker("Planned pelvis path", "points", size=0.025, color=PLAN_COLOR))
    viewer.add_marker(Marker("Reference pelvis path", "points", size=0.025, color=REFERENCE_COLOR))
    print(f"viewer: {viewer_url(viewer)}  ({len(joint_q) - 1} steps, {len(plan_steps)} plans, horizon {horizon})")

    valid = torch.ones(1, horizon, dtype=torch.bool)
    for t in range(len(joint_q)):
        plan = max(int(np.searchsorted(plan_steps, t, side="right")) - 1, 0)
        offset = min(max(t - int(plan_steps[plan]) + lookahead, 1), horizon)  # rows hold states after each step
        wp.to_torch(state.joint_q).copy_(joint_q[t])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        viewer.begin_frame(t * CONTROL_DT)
        for entity, poses in planned.items():
            viewer.set_ghost_poses(f"Plan: {entity}", poses[plan, offset - 1][None])
        viewer.set_marker_points("Planned pelvis path", planned["robot"][plan, :, pelvis, :3][None], valid)
        window = reference[int(plan_steps[plan]) + 1 : int(plan_steps[plan]) + 1 + horizon]
        viewer.set_marker_points("Reference pelvis path", torch.as_tensor(window)[None], valid[:, : len(window)])
        viewer.log_state(state)
        viewer.end_frame(pace=True)
        timeline.append(viewer.frame_id, t, viewer.frame, None)
    print("published every frame; scrub the timeline in the browser. Ctrl+C to stop.")
    try:
        while viewer.is_running():
            sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
