"""View a checkpointed NewRL prior trajectory.

Examples::

    .venv/bin/python scripts/view_prior.py ../../jump-priors/native/AS2Maneuver.pt \
        --task AS2Maneuver --world 0 --viewer browser
    .venv/bin/python scripts/view_prior.py ../../jump-priors/native/G1Maneuver.pt \
        --task G1Maneuver --world 3 --viewer mp4 --output /tmp/g1_jump.mp4

The archive must contain simulator and MDP checkpoints. Playback restores the
exact decision state saved before each action, so the video shows the recorded
prior trajectory without re-executing it or applying reset randomization.
"""

import argparse
from dataclasses import replace
from pathlib import Path
from time import sleep

import torch

from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment
from newrl.tasks.locomotion.configs import AS2LocoFlat, G1LocoFlat
from newrl.tasks.maneuver.configs import MANEUVER_TASKS
from newrl.utils.status import viewer_url
from newrl.visualizations.configs import BrowserViewerConfig, Mp4ViewerConfig
from newrl.visualizations.timeline import Timeline


def parkour_task(motion):
    from maneuver.direct.robust_parkour import setup

    root = Path(__file__).resolve().parents[1] / "outputs/shooting"
    return setup(root, motion, 1, 94351)[0]


TASKS = {
    "G1Vault": lambda: parkour_task("vault"),
    "G1WallFlip": lambda: parkour_task("wallflip"),
    "AS2LocoFlat": AS2LocoFlat,
    "G1LocoFlat": G1LocoFlat,
    **MANEUVER_TASKS,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="checkpointed prior .pt archive")
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--world", type=int, default=0, help="world sequence in the archive")
    parser.add_argument("--viewer", choices=("browser", "mp4"), default="browser")
    parser.add_argument("--output", type=Path, default=None, help="MP4 output path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--pace", action="store_true", help="pace browser playback in real time")
    args = parser.parse_args()

    prior = ReplayBuffer.from_rollout(args.archive)
    if len(prior.checkpoint_rows) != prior.filled:
        raise ValueError(
            f"{args.archive} has no complete checkpoints. Recollect it with checkpoint capture enabled."
        )
    if not 0 <= args.world < prior.num_envs:
        raise ValueError(f"--world must be in [0, {prior.num_envs})")

    task = replace(
        TASKS[args.task](),
        num_envs=1,
        graph_capture=False,
        device=args.device,
    )
    # The jump priors were collected with pushes disabled. Perturbations have
    # checkpoint state of their own, so the scene must match the archive.
    task.mdp.perturbations = {}
    env = StatefulEnvironment(task)
    env.reset()
    sim0, mdp0 = prior.checkpoint_rows[0]
    env.reset_to(sim0[args.world : args.world + 1].to(env.device), mdp0[args.world : args.world + 1].to(env.device))

    if args.viewer == "browser":
        viewer_config = BrowserViewerConfig(port=args.port, task_visualizations=False)
    else:
        output = args.output or Path(f"{args.archive.stem}-world{args.world}.mp4")
        viewer_config = Mp4ViewerConfig(path=str(output))
    viewer = viewer_config.build(env, timeline=Timeline(prior.filled + 1, 512 * 1024**2, env.control_dt)) \
        if args.viewer == "browser" else viewer_config.build(env)
    viewer.set_model(env.model)
    print(f"archive: {args.archive}  task: {args.task}  world: {args.world}  steps: {prior.filled}")
    url = viewer_url(viewer)
    if url is not None:
        print(f"viewer: {url}")

    for step, (sim, mdp) in enumerate(prior.checkpoint_rows):
        env.reset_to(sim[args.world : args.world + 1].to(env.device), mdp[args.world : args.world + 1].to(env.device))
        viewer.begin_frame(step * env.control_dt)
        viewer.log_state(env.state)
        if args.viewer == "browser":
            viewer.end_frame(pace=args.pace)
            viewer.timeline.append(viewer.frame_id, step, viewer.keyframe(), None)
        else:
            viewer.end_frame()

    if args.viewer == "mp4":
        viewer.close()
        print(f"wrote: {args.output or Path(f'{args.archive.stem}-world{args.world}.mp4')}")
        return
    print("published every frame; scrub the browser timeline. Ctrl+C to stop.")
    try:
        while viewer.is_running():
            sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
