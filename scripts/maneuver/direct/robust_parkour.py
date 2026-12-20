"""Optimize one G1 parkour action sequence over matched reset batches."""

import argparse
import json
import time
from pathlib import Path
from typing import override

import numpy as np
import torch
from newrl.algos.common.replay import ReplayBuffer, rollout_row
from newrl.core.env import StatefulEnvironment
from newrl.core.terrain import Terrain, TerrainConfig
from newrl.sensors import ContactSensorConfig
from newrl.tasks.maneuver.configs import G1Maneuver, ManeuverGoal
from newrl.terrains.core import TerrainMesh, add_terrain_box
from tensordict import TensorDict


def setup(root, task, n, seed):
    packet = np.load(root / "refs" / f"{task}.npz")
    x, y, z, hx, hy, hz = packet["platforms"][1]
    x -= packet["qpos"][0, 0]

    class Obstacle(TerrainConfig):
        @override
        def build(self, builder):
            ground = builder.shape_count
            builder.add_ground_plane()
            box = builder.shape_count
            add_terrain_box(builder, TerrainMesh(), x, y, hx, hy, z + hz, 0, "obstacle")
            return Terrain(shape_groups={"obstacle": (box,), "ground": (ground,)})

    T = 145 if task == "vault" else 152
    cfg = G1Maneuver(goal=ManeuverGoal(horizon=T))
    cfg.terrain = Obstacle()
    cfg.num_envs = n
    cfg.mdp.seed = seed
    feet = "(left|right)_ankle_roll_link"
    for label, body, group in [
        (
            "plant",
            "right_wrist_yaw_link" if task == "vault" else "left_ankle_roll_link",
            "obstacle",
        ),
        ("foot_box", feet, "obstacle"),
        ("floor", feet, "ground"),
    ]:
        cfg.sensors[label] = ContactSensorConfig("robot", body, terrain_groups=(group,))
    cfg.output_physical_fields = (
        ("robot", "body_pose_w"),
        ("plant", "force_w"),
        ("foot_box", "loaded"),
        ("floor", "loaded"),
    )
    return cfg, x + hx


def step(env, cmd):
    decision = TensorDict(
        {"action": cmd.expand(env.num_envs, -1).contiguous()}, [env.num_envs]
    )
    return decision, env.step_(decision)["next"]


def features(row, ids):
    p = row["physical_state"]
    body = p["robot", "body_pose_w"][:, ids]
    return torch.cat(
        [
            body[:, 0],
            body[:, 1:, :3].flatten(1),
            p["plant", "force_w"].flatten(1).norm(dim=1, keepdim=True),
            p["foot_box", "loaded"].any(-1, keepdim=True),
            p["floor", "loaded"].any(-1, keepdim=True),
        ],
        1,
    )


def metrics(t, wall, edge):
    if not torch.isfinite(t).all():
        raise ValueError("Nonfinite pose or contact trace")
    upright = 1 - 2 * t[:, :, 3:5].square().sum(2)
    plant = (t[:, :, 13] > 5).int().cumsum(0) >= 2
    floor = t[:, :, 15].bool()
    if wall:
        event = plant & (upright < -0.7) & (t[:, :, 2] > 0.75)
        passed = event.int().cumsum(0) > 0
        recovered = passed & (upright > 0.7) & (t[:, :, 2] > 0.35)
    else:
        # Both ankles need 14 cm margin past the far edge. Reject foot strikes.
        clear = (
            (t[:, :, 0] > edge)
            & (t[:, :, 7] > edge + 0.14)
            & (t[:, :, 10] > edge + 0.14)
        )
        clean = t[:, :, 14].cumsum(0) == 0
        event = (
            plant
            & clean
            & clear
            & (upright > 0.3)
            & (t[:, :, 2] > 0.45)
            & (t[:, :, 1].abs() < 0.85)
        )
        passed = event.int().cumsum(0) > 0
        recovered = passed & clear & (upright > 0.7) & (t[:, :, 2] > 0.35)
    touchdown = (recovered & floor).any(0)
    finish = touchdown & (
        (t[-5:, :, 2] > 0.6) & (upright[-5:] > 0.85) & floor[-5:]
    ).all(0)
    return plant[-1], passed[-1], touchdown, finish, event


def counts(data):
    return {
        k: int(v.sum())
        for k, v in zip(["plant", "passed", "touchdown", "finish"], data[:4])
    }


def search(env, ids, actions, ref, edge, wall, rounds, recovery):
    # Shared perturbations across reset states. Optimize by deterministic
    # coordinate search over smooth, local perturbations to the command.
    N = env.num_envs
    R = 64 if recovery else 32
    C = N // R
    dev = env.device
    env.reset()
    for cmd in actions[:60]:
        step(env, cmd)
    ix = torch.arange(N, device=dev) % R
    cp = tuple(v[ix] for v in env.snapshot())
    A = actions.clone()
    T = len(A)

    for i in range(rounds):
        controls = A[:, None].repeat(1, C, 1)
        start = [66, 78, 86, 92, 98, 104, 110, 116, 121, 126, 132, 136][i % 12]
        if i % 12 == 0 and i:
            env.reset()
            for cmd in A[:60]:
                step(env, cmd)
            cp = tuple(v[ix] for v in env.snapshot())
        width = [9, 6, 4, 3][(i // 12) % 4]
        h = [0.24, 0.14, 0.085, 0.045][(i // 12) % 4]
        if recovery:
            start = (
                [86, 90, 94, 98, 100, 103, 106, 110, 113, 116, 120, 124]
                if not wall
                else [94, 100, 106, 112, 115, 118, 121, 124, 128, 132, 136, 142]
            )[i % 12]
        # Both signs for each joint, with two perturbation magnitudes.
        delta = torch.eye(29, device=dev)
        moves = torch.cat((delta, -delta, delta * 0.3, -delta * 0.3))
        if recovery:
            moves = moves[:58]
        pulse = (1 - (torch.arange(T, device=dev) - start).abs() / width).clamp_min(0)
        pulse[:60] = 0
        controls[:, 1 : 1 + len(moves)] += h * pulse[:, None, None] * moves
        controls.clamp_(-5, 5)
        env.restore(*cp)
        trace = []
        for cmd in controls[60:]:
            _, out = step(env, cmd.repeat_interleave(R, 0))
            trace.append(features(out, ids))
        tr = torch.stack(trace)
        plant, passed, touchdown, finish, _ = metrics(tr, wall, edge)
        dist = (tr[:, :, :3] - ref[61:, None, :3]).square().sum(-1)
        angle = 1 - (tr[:, :, 3:7] * ref[61:, None, 3:7]).sum(-1).square()
        tracking = torch.exp(-6 * dist - 3 * angle)
        # Value partial completion. Keep an incentive for stable recovery.
        up = 1 - 2 * tr[:, :, 3:5].square().sum(-1)
        score = (
            plant * 0.3
            + passed * 1.0
            + touchdown * 1.2
            + finish * 5.0
            + tracking[23:].mean(0)
            + tracking[-12:].mean(0)
        )
        if not wall:
            height = tr[48:64, :, 2]
            progress = tr[48:64, :, [0, 7, 10]].amin(2)
            reward = (
                ((progress - edge) * 5).clamp(-1, 1)
                + (height - 0.45).clamp(-0.3, 0.3) * 3
                + 2 * up[48:64]
            )
            score += reward.mean(0) + tracking[35:62].mean(0) * 2 - tr[:, :, 14].amax(0)
        else:
            score += 0.5 * (up[-20:].mean(0) + tr[-20:, :, 2].mean(0))
        if recovery:
            score += finish * 7 + touchdown * 1.8 + passed * 1.5
            if wall:
                score += ((up[-29:] + 1) * tr[-29:, :, 2]).mean(0)
            else:
                score += tracking[49:64].mean(0)
        quality = score.view(C, R).mean(1)
        win = int(quality.argmax())
        A = controls[:, win].clone()
        print(
            i,
            start,
            win,
            float(quality[win]),
            [int(a.view(C, R)[win].sum()) for a in (plant, passed, touchdown, finish)],
            flush=True,
        )
    return A


@torch.no_grad()
def run(args):
    base = args.root
    task = args.task
    wall = task == "wallflip"
    folder = args.out / task
    folder.mkdir(parents=True, exist_ok=False)
    data = np.load(base / args.source / task / (args.stage + ".npz"))
    cfg, edge = setup(base, task, 4096, args.train_seed)
    env = StatefulEnvironment(cfg)
    dev = env.device
    robot = env.scene.entities["robot"]
    ids = [
        robot.find_bodies(b)[0][0]
        for b in ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]
    ]
    names = [j.split("/")[-1] for j in robot.joint_names]

    def validated_actions(packet):
        if list(packet["names"]) != names:
            raise ValueError("Joint order mismatch")
        actions = torch.as_tensor(packet["actions"], device=dev)
        if (
            actions.shape != (152 if wall else 145, len(names))
            or not torch.isfinite(actions).all()
            or actions.abs().max() > 5
        ):
            raise ValueError("Invalid action sequence")
        return actions

    a = validated_actions(data)
    ref = torch.as_tensor(
        np.load(base / "final" / task / "baseline.npz")["reference"], device=dev
    )
    t = time.monotonic()
    if args.replay:
        A = validated_actions(np.load(args.replay))
    else:
        init = validated_actions(np.load(args.warm)) if args.warm else a
        A = search(env, ids, init, ref, edge, wall, args.rounds, args.warm is not None)
    if A.shape != a.shape or not torch.isfinite(A).all() or A.abs().max() > 5:
        raise ValueError("Invalid actions")
    np.savez(folder / "actions.npz", actions=A.cpu().numpy(), names=names)
    seconds = time.monotonic() - t
    print("optimization", seconds, flush=True)
    evaluate(args, folder, a, A, ref, edge, wall, ids, seconds)


def evaluate(args, folder, a, A, ref, edge, wall, ids, seconds):
    cfg, _ = setup(args.root, args.task, 512, args.seed)
    env = StatefulEnvironment(cfg)
    initial = env.reset()
    cp = env.snapshot()
    summary = {"seed": args.seed, "worlds": 512, "seconds": seconds}
    for label, actions in [("baseline", a), ("optimized", A)]:
        env.restore(*cp)
        tr = torch.stack([features(step(env, cmd)[1], ids) for cmd in actions])
        data = metrics(tr, wall, edge)
        summary[label] = counts(data)
        print(label, summary[label], flush=True)
        np.savez_compressed(
            folder / (label + ".npz"),
            trace=tr.cpu().numpy(),
            event=data[-1].cpu().numpy(),
            finish=data[3].cpu().numpy(),
        )
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2))
    if args.collect:
        export(args, env, initial, cp, A, folder, ids, wall, edge)


def export(args, env, initial, cp, A, folder, ids, wall, edge):
    # Save the actual collection pass. Subsequent replays can diverge at impacts.
    env.restore(*cp)
    carry = initial
    records = []
    poses = []
    for cmd in A:
        sim, memory = env.snapshot()
        decision, out = step(env, cmd)
        records.append((sim, memory, rollout_row(carry, decision, out).clone()))
        poses.append(features(out, ids))
        carry = out
    t = torch.stack(poses)
    _plant, _passed, _touchdown, finish, event = metrics(t, wall, edge)
    up = 1 - 2 * t[:, :, 3:5].square().sum(-1)
    if wall:
        ready = (
            (event.int().cumsum(0) > 0)
            & (up > 0.7)
            & (t[:, :, 2] > 0.35)
            & t[:, :, 15].bool()
        )
    else:
        ready = event
    check = StatefulEnvironment(setup(args.root, args.task, 512, args.seed)[0])
    check.reset()
    good = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    valid = []
    for i, (sim, mem, row) in enumerate(records):
        perm = torch.arange(env.num_envs - 1, -1, -1, device=env.device)
        check.restore(sim[perm], mem[perm])
        _, result = step(check, row["action"][perm])
        result = result[perm]
        for k in ("observation", "reward", "done", "truncated", "terminated"):
            observed = result[k]
            expected = row["next", k]
            for x, y in (
                zip(observed.values(), expected.values())
                if isinstance(observed, TensorDict)
                else [(observed, expected)]
            ):
                good &= torch.isclose(x, y, atol=0.002, rtol=0.002).flatten(1).all(1)
        valid.append(good.clone())
    print("verified candidates", int(good.sum()), flush=True)
    ready = ready & torch.stack(valid)
    finish = finish & good
    archives = {}
    for name, mask in [("prefix", ready), ("complete", finish[None])]:
        last = int(mask.sum(1).argmax())
        selected = mask[last].nonzero().flatten()[:32]
        if not len(selected):
            continue
        length = last + 1 if name == "prefix" else len(A)
        replay = ReplayBuffer(length, len(selected), "cpu")
        for sim, memory, row in records[:length]:
            subset = row[selected]
            if replay.storage is None:
                replay.build(subset)
            replay.add_checkpoint(sim[selected], memory[selected])
            replay.add(subset)
        path = folder / (name + ".pt")
        replay.save(path)
        loaded = ReplayBuffer.from_rollout(path)
        assert loaded.filled == len(loaded.checkpoint_rows) == length
        assert bool(loaded.storage["next", "done"][-1].all()) == (length == len(A))
        assert not loaded.storage["next", "done"][:-1].any()
        torch.testing.assert_close(
            loaded.storage["observation"][1:],
            loaded.storage["next", "observation"][:-1],
        )
        # Check the deserialized rows against their source tensors. Each
        # source checkpoint was independently branched in reverse world order.
        for i, (sim, mem) in enumerate(loaded.checkpoint_rows):
            s, m, r = records[i]
            torch.testing.assert_close(sim, s[selected].cpu(), rtol=0, atol=0)
            torch.testing.assert_close(mem, m[selected].cpu(), rtol=0, atol=0)
            torch.testing.assert_close(
                loaded.storage[i], r[selected].cpu(), rtol=0, atol=0
            )
        archives[name] = {"steps": length, "world_ids": selected.tolist()}
        print("verified", name, len(selected), length, flush=True)
    np.savez_compressed(
        folder / "collection.npz",
        trace=t.cpu().numpy(),
        ready=ready.cpu().numpy(),
        finish=finish.cpu().numpy(),
    )
    (folder / "archives.json").write_text(json.dumps(archives, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["vault", "wallflip"])
    p.add_argument("--root", type=Path, default=Path("outputs/shooting"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", default="final")
    p.add_argument("--stage", default="repaired")
    p.add_argument("--rounds", type=int, default=36)
    p.add_argument("--train-seed", type=int, default=943)
    p.add_argument("--seed", type=int, default=21709)
    p.add_argument("--collect", action="store_true")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--replay", type=Path)
    inputs.add_argument("--warm", type=Path)
    args = p.parse_args()
    run(args)
