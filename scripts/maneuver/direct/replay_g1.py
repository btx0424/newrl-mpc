"""Evaluate direct, unmodified G1 commands under stationary NewRL resets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import (
    G1FrontFlip,
    G1JumpTurn90,
    G1JumpTurn270,
    G1RightFlip,
)
from tensordict import TensorDict


@torch.no_grad()
def replay(folder, worlds, seed):
    receipt = json.loads((folder / "receipt.json").read_text())
    if not receipt["ok"]:
        raise ValueError("Unsuccessful solver receipt")
    angle = receipt["angle"]
    torch.manual_seed(seed)
    cfg = {
        90: G1JumpTurn90,
        270: G1JumpTurn270,
        "stand_front360": G1FrontFlip,
        "stand_right360": G1RightFlip,
    }[angle]()
    cfg.num_envs = worlds
    cfg.output_physical_fields = (("robot", "body_pose_w"),)
    env = StatefulEnvironment(cfg)
    robot = env.scene.entities["robot"]
    (root,), _ = robot.find_bodies(cfg.mdp.root_body)
    clip = np.load(folder / "actions.npz")
    if list(clip["names"]) != [n.split("/")[-1] for n in robot.joint_names]:
        raise ValueError("Incorrect joint order")
    commands = torch.as_tensor(clip["actions"], device=env.device)
    if (
        commands.shape != (cfg.mdp.goal.horizon, env.action_dim)
        or not torch.isfinite(commands).all()
        or commands.abs().max() > 5
    ):
        raise ValueError("Invalid action sequence")
    env.reset()
    trace = []
    for action in commands:
        row = TensorDict({"action": action.expand(worlds, -1).contiguous()}, batch_size=[worlds])
        out = env.step_(row)["next"]
        m = env.mdp_state
        pose = out["physical_state", "robot", "body_pose_w"][:, root]
        trace.append(
            torch.stack(
                [
                    pose[:, 2],
                    torch.rad2deg(m["maneuver_rotation"][:, 0]),
                    1 - 2 * pose[:, 3:5].square().sum(-1),
                    m["maneuver_air_steps"][:, 0],
                    m["maneuver_stable_steps"][:, 0],
                    m["maneuver_landed"][:, 0],
                    m["maneuver_touchdown"].norm(dim=-1),
                ],
                dim=1,
            )
        )
    data = torch.stack(trace).cpu().numpy()
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite replay")
    ok = out["reward", "task"][:, 0] > 0
    summary = {
        "task": cfg.name,
        "worlds": worlds,
        "seed": seed,
        "successes": int(ok.sum()),
        "max_air_steps": float(np.median(data[:, :, 3].max(0))),
        "landed": int(data[-1, :, 5].sum()),
        "final_rotation_deg": float(np.median(data[-1, :, 1])),
        "final_height_m": float(np.median(data[-1, :, 0])),
        "stable": int((data[-1, :, 4] >= cfg.mdp.goal.stable_steps).sum()),
    }
    np.savez(
        folder / "trace.npz",
        data=data,
        success=ok.cpu().numpy(),
        fields=[
            "height",
            "rotation_deg",
            "upright",
            "air_steps",
            "stable_steps",
            "landed",
            "touchdown_radius",
        ],
    )
    (folder / "evaluation.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    for folder in args.folders:
        replay(folder, args.worlds, args.seed)
