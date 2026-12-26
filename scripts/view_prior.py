"""View checkpointed NewRL prior trajectories: one archive or every archive in a folder.

Examples::

    # Every prior in a folder; pick one from the Prior dropdown in the browser.
    .venv/bin/python scripts/view_prior.py ../../jump-priors/native-recovery/complete
    # One archive; the task is inferred from its name.
    .venv/bin/python scripts/view_prior.py outputs/maneuver_priors/G1JumpTurn90Sparse.pt --world 3
    # Render each archive in a folder to its own MP4.
    .venv/bin/python scripts/view_prior.py outputs/maneuver_priors --viewer mp4 --output /tmp/priors

The task is the archive name (``G1JumpTurn90.pt`` -> ``G1JumpTurn90``) or, for
the parkour priors, the motion folder (``vault/prefix.pt`` -> ``G1Vault``).
Pass ``--task`` to override. Sparse and Shaped archives repeat the simulator
states of their base archive, so a folder skips them unless ``--variants`` is set.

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
MOTION_FOLDERS = {"vault": "G1Vault", "wallflip": "G1WallFlip"}
VARIANTS = ("Sparse", "Shaped")


def infer_task(archive: Path) -> str | None:
    if archive.stem in TASKS:
        return archive.stem
    return MOTION_FOLDERS.get(archive.parent.name)


def find_archives(path: Path, recursive: bool, variants: bool) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    archives = sorted(path.rglob("*.pt") if recursive else path.glob("*.pt"))
    if not variants:
        names = {a.with_suffix("") for a in archives}
        archives = [a for a in archives if not any(
            a.stem.endswith(v) and a.with_name(a.stem[: -len(v)]) in names for v in VARIANTS
        )]
    return archives


def load_prior(archive: Path, task_name: str, args):
    """Build the task and restore the archive's first checkpoint.

    Raises ValueError for archives that cannot be replayed with this NewRL.
    """
    prior = ReplayBuffer.from_rollout(archive)
    if len(prior.checkpoint_rows) != prior.filled:
        raise ValueError("no complete checkpoints (recollect it with checkpoint capture enabled)")
    world = min(args.world, prior.num_envs - 1)
    task = replace(TASKS[task_name](), num_envs=1, graph_capture=False, device=args.device)
    # The jump priors were collected with pushes disabled. Perturbations have
    # checkpoint state of their own, so the scene must match the archive.
    task.mdp.perturbations = {}
    env = StatefulEnvironment(task)
    env.reset()
    try:
        restore(env, prior, world, 0)
    except ValueError as error:
        # Archives from an older NewRL lack checkpoint fields of the current simulator.
        raise ValueError(f"{error}; recollect it with the current NewRL") from error
    return env, prior, world


def restore(env, prior, world: int, step: int) -> None:
    sim, mdp = prior.checkpoint_rows[step]
    env.reset_to(sim[world : world + 1].to(env.device), mdp[world : world + 1].to(env.device))


def usable(catalog, args):
    """Keep the archives that can be replayed here, reporting the others."""
    kept = []
    for label, archive, task in catalog:
        try:
            load_prior(archive, task, args)
        except ValueError as error:
            print(f"skip {label}: {error}")
            continue
        kept.append((label, archive, task))
    return kept


def loop_until_choice(viewer, env, prior, world: int) -> str | None:
    """Loop the motion in the live view until the browser asks for another archive. None means stop."""
    step = 0
    try:
        while viewer.is_running():
            choice = viewer.take_selection()
            if choice is not None:
                return choice
            if viewer.is_paused():
                sleep(0.05)
                continue
            restore(env, prior, world, step)
            viewer.begin_frame(step * env.control_dt, jump=step == 0)
            viewer.log_state(env.state)
            viewer.end_frame()
            step = (step + 1) % prior.filled
    except KeyboardInterrupt:
        pass
    return None


def browse(catalog, args) -> None:
    """Show one archive at a time; the browser's Prior dropdown switches between them."""
    labels = [label for label, _, _ in catalog]
    index = 0
    while True:
        label, archive, task = catalog[index]
        env, prior, world = load_prior(archive, task, args)
        viewer = BrowserViewerConfig(port=args.port, task_visualizations=False).build(
            env, timeline=Timeline(prior.filled + 1, 512 * 1024**2, env.control_dt))
        viewer.set_model(env.model)
        viewer.set_selection(labels, label)
        print(f"archive: {archive}  task: {task}  world: {world}/{prior.num_envs}  steps: {prior.filled}")
        url = viewer_url(viewer)
        if url is not None:
            print(f"viewer: {url}")
        for step in range(prior.filled):
            restore(env, prior, world, step)
            viewer.begin_frame(step * env.control_dt)
            viewer.log_state(env.state)
            viewer.end_frame(pace=False)
            viewer.timeline.append(viewer.frame_id, step, viewer.keyframe(), None)
        print("looping the motion; choose another prior or scrub the timeline in the browser. Ctrl+C to stop.")
        choice = loop_until_choice(viewer, env, prior, world)
        viewer.close()
        del env
        if choice is None:
            return
        index = labels.index(choice)


def render_mp4(archive: Path, task_name: str, args) -> None:
    env, prior, world = load_prior(archive, task_name, args)
    if args.output is None:
        output = Path(f"{archive.stem}-world{world}.mp4")
    elif args.output.suffix == ".mp4":
        output = args.output
    else:
        output = args.output / f"{archive.stem}-world{world}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    viewer = Mp4ViewerConfig(path=str(output)).build(env)
    viewer.set_model(env.model)
    print(f"archive: {archive}  task: {task_name}  world: {world}/{prior.num_envs}  steps: {prior.filled}")
    for step in range(prior.filled):
        restore(env, prior, world, step)
        viewer.begin_frame(step * env.control_dt)
        viewer.log_state(env.state)
        viewer.end_frame()
    viewer.close()
    print(f"wrote: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="checkpointed prior .pt archive, or a folder of them")
    parser.add_argument("--task", choices=tuple(TASKS), default=None,
                        help="task for every archive (default: inferred from each archive)")
    parser.add_argument("--world", type=int, default=0, help="world sequence in each archive (clipped to its size)")
    parser.add_argument("--recursive", action="store_true", help="also search subfolders")
    parser.add_argument("--variants", action="store_true", help="include Sparse and Shaped archives in a folder")
    parser.add_argument("--viewer", choices=("browser", "mp4"), default="browser")
    parser.add_argument("--output", type=Path, default=None,
                        help="MP4 file for one archive, or folder for several (default: current folder)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    if args.world < 0:
        parser.error("--world must be nonnegative")

    root = args.path if args.path.is_dir() else args.path.parent
    catalog = []
    for archive in find_archives(args.path, args.recursive, args.variants):
        task = args.task or infer_task(archive)
        if task is None:
            print(f"skip {archive}: cannot infer its task; pass --task")
        else:
            catalog.append((str(archive.relative_to(root)), archive, task))
    if not catalog:
        parser.error(f"no viewable archives in {args.path}")
    if args.viewer == "browser":
        catalog = usable(catalog, args)
        if not catalog:
            parser.error("none of the archives can be replayed with this NewRL")
        browse(catalog, args)
        return
    if args.output is not None and args.output.suffix == ".mp4" and len(catalog) > 1:
        parser.error("--output must be a folder when rendering several archives")
    for label, archive, task in catalog:
        try:
            render_mp4(archive, task, args)
        except ValueError as error:
            print(f"skip {label}: {error}")


if __name__ == "__main__":
    main()
