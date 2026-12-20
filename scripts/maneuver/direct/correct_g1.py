"""Damped Gauss-Newton correction of G1 launch or recovery, with a central difference Jacobian."""

import argparse
import json
import time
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
def correct(folder, wide=False, launch=False):
    started = time.perf_counter()
    receipt = json.loads((folder / "receipt.json").read_text())
    clip = np.load(folder / "actions.npz")
    cfg = {
        90: G1JumpTurn90,
        270: G1JumpTurn270,
        "stand_front360": G1FrontFlip,
        "stand_right360": G1RightFlip,
    }[receipt["angle"]]()
    # Evaluate every column of the Jacobian from the same nominal stance.
    cfg.mdp.uniform_joint_position = {
        k: ((l + h) / 2,) * 2 for k, (l, h) in cfg.mdp.uniform_joint_position.items()
    }
    knots = 6
    dofs = 12
    n = knots * dofs
    worlds = cfg.num_envs = 2 * n + 1
    cfg.output_physical_fields = (("robot", "body_pose_w"),)
    env = StatefulEnvironment(cfg)
    robot = env.scene.entities["robot"]
    (base,), _ = robot.find_bodies(cfg.mdp.root_body)
    if list(clip["names"]) != [j.split("/")[-1] for j in robot.joint_names] or not all(
        j.startswith(("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"))
        for j in clip["names"][:dofs]
    ):
        raise ValueError("Unexpected leg ordering")
    device = env.device
    nominal = torch.tensor(clip["actions"], device=device)
    ref = torch.as_tensor(clip["reference"], device=device, dtype=torch.float32)
    turn270 = receipt["angle"] == 270
    flip = isinstance(receipt["angle"], str)
    lead = (8 if wide else 6) if turn270 else 0
    if flip:
        lead = 10 if wide else 6
    if launch:
        lead = 36
    first = sum(receipt["phase_steps"][:2]) - lead

    def step(a):
        return env.step_(TensorDict({"action": a.contiguous()}, batch_size=[worlds]))["next"]

    env.reset()
    for a in nominal[:first]:
        step(a.expand(worlds, -1))
    start = env.snapshot()
    eye = torch.eye(n, device=device)
    x = torch.zeros(n, device=device)
    offsets = torch.cat([x[None], eye, -eye])
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    ready = time.perf_counter()
    best = float("inf")
    ends = (56, 64, 70, 76, 84, 92) if turn270 else (64, 76, 92)
    if flip:
        ends = (60, 66, 74, 82, 92)
    if launch:
        ends = (31, 41, 49, 53, 59, 65, 73, 83, 92)
    iterations = 14 if launch else (16 if wide else 30) if turn270 or flip else 10
    for end in ends:
        damping = 0.1
        for iteration in range(iterations):
            h = 0.004
            if turn270 or flip:
                h = (0.08 if end <= 70 else 0.035) if wide else (0.025 if end <= 64 else 0.001)
            if launch:
                h = 0.005 if end <= 53 else 0.002
            controls = nominal[first:].expand(worlds, -1, -1).clone()
            params = (x + h * offsets).view(worlds, knots, dofs)
            controls[:, :, :dofs] += torch.nn.functional.interpolate(
                params.transpose(1, 2), size=len(nominal) - first, mode="linear", align_corners=True
            ).transpose(1, 2)
            controls.clamp_(-5, 5)
            env.restore(*start)
            errors = []
            for t, a in enumerate(controls.transpose(0, 1), first):
                result = step(a)
                pose = result["physical_state", "robot", "body_pose_w"][:, base]
                if launch and t % 2 == 0 and t < end:
                    continue
                if not launch and ((t < (54 if flip else 48) and (wide or flip)) or (t % 2 and t < end)):
                    continue
                target = ref[min((t + 1) // 2, len(ref) - 1)]
                delta = pose[:, :3] - target[:3]
                delta[:, :2] -= env.mdp_state["maneuver_origin"][:, :2]
                delta[:, 2] = pose[:, 2] - target[2]
                if launch and t < 54:
                    q = pose[:, 3:7]
                    sign = torch.sign((q * target[3:7]).sum(-1, keepdim=True))
                    errors.extend([delta, (q * sign - target[3:7]) * 0.4])
                    if t == end:
                        break
                    continue
                errors.extend(
                    [
                        delta,
                        pose[:, 3:5] * 0.35,
                        (env.mdp_state["maneuver_rotation"] - cfg.mdp.goal.rotation) * 0.12,
                    ]
                )
                if t == end:
                    break
            residual = torch.cat(errors, dim=1)
            if not torch.isfinite(residual).all():
                raise ValueError("Nonfinite landing residual")
            loss = float(residual[0].square().sum())
            if iteration == 0 or loss < best:
                best = loss
                accepted = x.clone()
                solution = controls[0].clone()
                jac = (residual[1 : n + 1] - residual[n + 1 :]) / (2 * h)
                e = residual[0].clone()
                damping = max(0.003, damping * 0.5)
            else:
                damping *= 4
            dx = torch.linalg.solve(jac @ jac.T + damping * eye, -jac @ e)
            x = accepted + dx.clamp(-0.12, 0.12)
            print(end, iteration, loss, best, int(result["reward", "task"][0, 0]), flush=True)
        x = accepted
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    timing = {"setup_and_prefix_s": ready - started, "iterations_s": time.perf_counter() - ready}
    out = folder / ("launch" if launch else ("wide" if wide else "corrected"))
    out.mkdir()
    receipt["correction"] = "launch Gauss-Newton" if launch else "landing Gauss-Newton"
    receipt.setdefault("correction_times", {})["launch" if launch else "wide" if wide else "initial"] = timing
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    np.savez(
        out / "actions.npz",
        actions=torch.cat([nominal[:first], solution]).cpu().numpy(),
        names=clip["names"],
        reference=clip["reference"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        motion = json.loads((folder / "receipt.json").read_text())["angle"]
        if motion == "stand_right360":
            correct(folder, launch=True)
            continue
        correct(folder)
        if motion != 90:
            correct(folder / "corrected", wide=True)
