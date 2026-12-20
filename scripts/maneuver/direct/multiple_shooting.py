"""Deterministic G1 multiple shooting in NewRL. Run from newrl-mpc."""

import argparse
import json
import time
from pathlib import Path
from typing import override

import numpy as np
import torch
from newrl.core.env import StatefulEnvironment, StatelessEnvironment
from newrl.core.terrain import Terrain, TerrainConfig
from newrl.sensors import ContactSensorConfig
from newrl.tasks.maneuver.configs import (
    G1JumpTurn90,
    G1Maneuver,
    G1RightFlip,
    ManeuverGoal,
)
from newrl.terrains.core import TerrainMesh, add_terrain_box
from tensordict import TensorDict


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def state(sim):
    return torch.cat((sim["joint_q"], sim["joint_qd"]), -1)


def align(x, target):
    q = x[..., 3:7]
    x[..., 3:7] = torch.where((q * target[..., 3:7]).sum(-1, keepdim=True) < 0, -q, q)
    return x


def normalize(x):
    x[..., 3:7] /= x[..., 3:7].norm(dim=-1, keepdim=True)
    return x


def finite(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite shooting data")
    return x


def solve_blocks(h, g, jac, defect, penalty):
    """Backward elimination for a chain of soft state continuity constraints.

    Each stage has increments [dx, du]. Introduce a temporary slack w with
    cost penalty*||w||^2 and dx_next = jac@[dx,du]+defect+w.
    Return the affine control and slack policies for forward substitution.
    """
    n = defect.size(-1)
    eye = torch.eye(n, device=g.device, dtype=g.dtype)
    P = eye * 0
    p = g[0, :n] * 0
    gains = []
    for i in reversed(range(len(h))):
        # Eliminate slack analytically before minimizing over controls.
        m = torch.linalg.inv_ex(eye + P / penalty)[0]
        S = m @ P
        s = m @ p
        H = h[i] + jac[i].T @ S @ jac[i]
        b = g[i] + jac[i].T @ (S @ defect[i] + s)
        k = -torch.linalg.solve_ex(H[n:, n:], torch.cat([H[n:, :n], b[n:, None]], 1))[0]
        P = H[:n, :n] + H[:n, n:] @ k[:, :n]
        P = (P + P.T) * 0.5
        p = b[:n] + H[:n, n:] @ k[:, n]
        gains.append((k, m, s))
    return gains[::-1]


def optimize(cfg, ref, commands, args):
    length = args.length
    T = len(commands)
    B = (T + length - 1) // length
    dev = ref.device
    n = ref.size(1)
    d = commands.size(1)
    D = n + length * d
    count = 2 * D + 1
    cfg.num_envs = B * count
    cfg.mdp.uniform_joint_position = {
        k: ((lo + hi) / 2,) * 2
        for k, (lo, hi) in cfg.mdp.uniform_joint_position.items()
    }
    env = StatelessEnvironment(cfg)
    sim, mdp, out = env.reset()
    initial = state(sim)
    assert (initial - initial[0]).abs().max() < 1e-5
    ids = torch.arange(B * length, device=dev).reshape(B, length)
    targets = ref[(ids + 1).clamp_max(T)]
    x = ref[::length][:B].clone()
    x[0] = initial[0]
    u = commands[ids.clamp_max(T - 1)].clone()
    seed = u.clone()
    # Scaled coordinates for derivatives and continuity.
    scale = ref.new_tensor(
        [0.08] * 3 + [0.08] * 4 + [0.2] * 29 + [0.6] * 3 + [1.5] * 3 + [3.0] * 29
    )
    weight = ref.new_tensor(
        [2.0] * 3
        + [1.6] * 4
        + [0.4] * 12
        + [0.2] * 17
        + [1.0] * 3
        + [0.7] * 3
        + [0.16] * 29
    )
    eye = torch.eye(D, device=dev)
    offsets = torch.cat([eye[:1] * 0, eye, -eye])

    def rollout(xb, ub):
        z = normalize(xb.reshape(-1, n).clone())
        sim["joint_q"].copy_(z[:, :36])
        sim["joint_qd"].copy_(z[:, 36:])
        final, _, _ = env.rollout_action_sequence(
            sim, mdp, ub.reshape(-1, length, d).contiguous(), initial_output=out
        )
        return finite(align(state(final).reshape(B, count, n), targets[:, None, -1]))

    # Pad a partial final block with a nominal extension for dynamics only.
    # Its end is scored by the independent full replay at the actual horizon.
    target = targets[:, -1]
    start = stamp()
    for iteration in range(args.iterations):
        phase = min(3, iteration * 4 // args.iterations)
        penalty = (2.0, 10.0, 50.0, 250.0)[phase]
        eps = (0.003, 0.002, 0.001, 0.0005)[phase] * (0.12, 1.0, 4.0, 0.4)[
            iteration % 4
        ]
        xb = x[:, None] + eps * offsets[None, :, :n] * scale
        xb[0] = x[0]
        ub = (
            u[:, None] + eps * offsets[None, :, n:].reshape(1, count, length, d)
        ).clamp(-5, 5)
        end = rollout(xb, ub)
        F = (
            ((end[:, 1 : D + 1] - end[:, D + 1 :]) / (2 * eps * scale))
            .transpose(1, 2)
            .double()
        )
        err = ((end[:, 0] - target) / scale).double()
        defect = err.clone()
        defect[:-1] = ((end[:-1, 0] - x[1:]) / scale).double()
        # Penalize intermediate state and final tracking plus action deviation.
        W = weight.double().square().expand(B, n).clone()
        W[:-1] *= 0.2
        H = F.mT @ (W[:, :, None] * F)
        g = (F.mT @ (W * err).unsqueeze(2)).squeeze(2)
        H.diagonal(dim1=1, dim2=2)[:, :n] += weight.square()
        g[:, :n] += ((x - ref[::length][:B]) / scale) * weight.square()
        H.diagonal(dim1=1, dim2=2)[:, n:] += 0.005
        g[:, n:] += 0.005 * (u - seed).flatten(1)
        H.diagonal(dim1=1, dim2=2).add_(0.02)
        room = (5 - u.abs()).reshape(B, -1)
        H.diagonal(dim1=1, dim2=2)[:, n:] += 0.01 / room.clamp_min(0.01).square()
        gains = solve_blocks(H, g, F, defect, penalty)
        delta = torch.zeros_like(g)
        for i, (k, m, s) in enumerate(gains):
            delta[i, n:] = k[:, :n] @ delta[i, :n] + k[:, n]
            if i + 1 < B:
                delta[i + 1, :n] = m @ (F[i] @ delta[i] + defect[i]) - s / penalty
        finite(delta)
        # Evaluate a deterministic line search in parallel, once per iteration.
        alpha = ref.new_tensor(
            [0.0, 0.003, 0.01, 0.03, 0.0625, 0.125, 0.25, 0.5, 0.75, 1.0]
        )
        dx = delta[:, :n].float() * scale
        du = delta[:, n:].float().view_as(u)
        trial_x = normalize(x[:, None] + alpha[None, :, None] * dx[:, None])
        trial_u = (u[:, None] + alpha[None, :, None, None] * du[:, None]).clamp(-5, 5)
        cols = torch.arange(count, device=dev) % len(alpha)
        test = rollout(trial_x[:, cols], trial_u[:, cols])[:, : len(alpha)]
        gap = ((test[:-1, :, None] - trial_x[1:, None, :]) / scale).square().sum(-1)
        loss = ((trial_x - ref[::length][:B, None]) / scale * weight).square().sum(-1)
        loss += (((test - target[:, None]) / scale).square() * W[:, None]).sum(-1)
        loss += 0.005 * (trial_u - seed[:, None]).square().sum((2, 3))
        cost = loss[0]
        back = []
        for i in range(B - 1):
            cost, prev = (cost[:, None] + penalty * gap[i]).min(0)
            cost += loss[i + 1]
            back.append(prev)
        trace = [finite(cost).argmin()]
        for prev in reversed(back):
            trace.append(prev.gather(0, trace[-1].view(1))[0])
        idx = torch.stack(trace[::-1])
        rows = torch.arange(B, device=dev)
        x, u = trial_x[rows, idx], trial_u[rows, idx]
        total = gap[rows[:-1], idx[:-1], idx[1:]].sum()
        print(
            iteration,
            int((idx != 0).sum()),
            "loss",
            float(cost.min()),
            "gap",
            float(total),
            "s",
            stamp() - start,
            flush=True,
        )
    defect = (test[rows[:-1], idx[:-1]] - x[1:]) / scale
    print("final scaled continuity residual", float(defect.norm()))
    np.savez(
        args.out / args.motion / "plan.npz",
        xs=x.cpu().numpy(),
        actions=u.cpu().numpy(),
        defect=defect.cpu().numpy(),
    )
    return (
        u.flatten(0, 1)[:T],
        x,
        torch.stack([k[:, :n].float() for k, _, _ in gains]),
        scale,
    )


@torch.no_grad()
def run(args):
    torch.manual_seed(31)
    start = stamp()
    task = args.motion
    park = task in ("vault", "wallflip")
    folder = args.out / task
    folder.mkdir(parents=True, exist_ok=False)
    if park:
        packet = dict(np.load(args.refs / (task + ".npz")))
        q = packet["qpos"]
        v = packet["qvel"]
        x, y, z, hx, hy, hz = packet["platforms"][1]
        x -= q[0, 0]
        q[:, 0] -= q[0, 0]

        class Obstacle(TerrainConfig):
            @override
            def build(self, builder):
                builder.add_ground_plane()
                box = builder.shape_count
                add_terrain_box(
                    builder, TerrainMesh(), x, y, hx, hy, z + hz, 0, "obstacle"
                )
                return Terrain(shape_groups={"obstacle": (box,)})

        stride = round(0.02 / packet["dt"])
        T = (len(q) - 2) // stride + 1

        def config():
            cfg = G1Maneuver(goal=ManeuverGoal(horizon=T))
            cfg.terrain = Obstacle()
            return cfg

        seed = np.load(args.refs / (task + "raw.npz"))
    else:
        config = {"G1JumpTurn90": G1JumpTurn90, "G1RightFlip": G1RightFlip}[task]
        seed = np.load(args.seeds / (task + "_actions.npz"))
        T = len(seed["actions"])
    cfg = config()
    N = cfg.num_envs = 512
    if park:
        body = "right_wrist_yaw_link" if task == "vault" else "left_ankle_roll_link"
        cfg.sensors["plant"] = ContactSensorConfig(
            "robot", body, terrain_groups=("obstacle",)
        )
        cfg.output_physical_fields = (("plant", "force_w"), ("feet_ground", "loaded"))
    cfg.mdp.seed = args.seed
    env = StatefulEnvironment(cfg)
    dev = env.device
    names = [j.split("/")[-1] for j in env.scene.entities["robot"].joint_names]
    if names != list(seed["names"]):
        raise ValueError("Incorrect seed joint order")

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float, device=dev)

    u = tensor(seed["actions"])

    def step(a):
        return env.step_(
            TensorDict({"action": a.expand(N, -1).contiguous()}, batch_size=[N])
        )["next"]

    def nominal():
        low, high = env.mdp._reset_bounds
        old = low.clone(), high.clone()
        low.copy_((low + high) * 0.5)
        high.copy_(low)
        env.reset()
        low.copy_(old[0])
        high.copy_(old[1])

    nominal()
    if park:
        from newrl.utils.math import quat_rotate

        order = [list(packet["joint_names"]).index(j) for j in names]
        rot = q[:, [4, 5, 6, 3]]
        w = quat_rotate(tensor(rot), tensor(v[:, 3:6])).cpu().numpy()
        idx = np.minimum(np.arange(T + 1) * stride, len(q) - 1)
        ref = tensor(
            np.c_[q[:, :3], rot, q[:, 7:][:, order], v[:, :3], w, v[:, 6:][:, order]][
                idx
            ]
        )
    else:
        trace = [state(env.snapshot()[0])[0]]
        for a in u:
            step(a)
            trace.append(state(env.snapshot()[0])[0])
        ref = torch.stack(trace)

    env.reset()
    init = env.snapshot()
    metrics = {
        "reset_seed": args.seed,
        "worlds": N,
        "settings": {k: str(v) for k, v in vars(args).items()},
    }

    def evaluate(a, label):
        if a.shape != (T, 29) or finite(a).abs().max() > 5:
            raise ValueError("Invalid command sequence")
        t = stamp()
        env.restore(*init)
        rows = []
        contacts = []
        for cmd in a:
            result = step(cmd)
            if park:
                contacts.append(
                    torch.stack(
                        [
                            result["physical_state", "plant", "force_w"]
                            .flatten(1)
                            .norm(dim=1),
                            result["physical_state", "feet_ground", "loaded"].any(-1),
                        ],
                        1,
                    )
                )
            rows.append(state(env.snapshot()[0])[:, :7])
        tr = finite(torch.stack(rows))
        upright = 1 - 2 * tr[:, :, 3:5].square().sum(2)
        stand = ((tr[:, :, 2] > 0.6) & (upright > 0.85))[-5:].all(0)
        high = ((upright < -0.7) & (tr[:, :, 2] > 0.75)).any(0)
        if park:
            forces = torch.stack(contacts)
            hit = (forces[80:112, :, 0] > 5).sum(0) >= 2
            landed = forces[-5:, :, 1].bool().all(0)
            ok = (
                stand
                & hit
                & landed
                & (tr[-1, :, 0] > x + hx if task == "vault" else high)
            )
            print(
                "hit",
                int(hit.sum()),
                "stand",
                int(stand.sum()),
                "landed",
                int(landed.sum()),
            )
            np.save(folder / (label + "_contact.npy"), forces.cpu().numpy())
        else:
            ok = result["reward", "task"][:, 0] > 0
        metrics[label] = {
            "success": int(ok.sum()),
            "stand": int(stand.sum()),
            "high": int(high.sum()),
            "s": stamp() - t,
        }
        if park:
            metrics[label].update(plant=int(hit.sum()), grounded=int(landed.sum()))
        print(label, metrics[label], flush=True)
        np.savez_compressed(
            folder / (label + ".npz"),
            actions=a.cpu().numpy(),
            names=names,
            success=ok.cpu().numpy(),
            trace=tr.cpu().numpy(),
            reference=ref.cpu().numpy(),
        )

    if args.replay:
        with np.load(args.replay) as packet:
            if list(packet["names"]) != names:
                raise ValueError("Incorrect replay joint order")
            evaluate(tensor(packet["actions"]), "heldout")
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return
    evaluate(u, "baseline")
    if not park:
        u = u.clone()
        if task == "G1JumpTurn90":
            u[35:53, :12] *= 0.52
        else:
            u[22:38, :12] *= 0.96
        evaluate(u, "perturbed")
    begin = stamp()
    if args.resume:
        d = np.load(args.resume / task / "projected.npz")
        if list(d["names"]) != names:
            raise ValueError("Incorrect projected joint order")
        result = tensor(d["actions"])
        candidates = result[:, None]
        chosen = 0
    else:
        result, xs, gains, scale = optimize(config(), ref, u, args)
    if not args.resume:
        metrics["optimization_s"] = stamp() - begin
    evaluate(result, "projected" if args.resume else "shooting")
    if park and not args.resume:
        nominal()
        projection_start = stamp()
        fixed = []
        rows = []
        force = []
        # Deterministic line search over feedback strength and trust radius.
        grid = torch.cartesian_prod(
            torch.linspace(0.3, 1.3, 16, device=dev),
            torch.linspace(0.04, 0.34, 8, device=dev),
            tensor([0.5, 0.75, 1.0, 1.25]),
        )
        for i, k in enumerate(gains):
            err = align(state(env.snapshot()[0]), xs[i]) - xs[i]
            gain = grid[:, 0] if i * args.length < 78 else grid[:, 2]
            adjust = (
                ((err / scale) @ k.T * gain[:, None])
                .view(N, args.length, -1)
                .transpose(0, 1)
            )
            adjust = adjust.clamp(-grid[:, 1, None], grid[:, 1, None])
            for a, b in zip(result[i * args.length : (i + 1) * args.length], adjust):
                fixed.append((a + b).clamp(-5, 5))
                row = step(fixed[-1])
                force.append(
                    row["physical_state", "plant", "force_w"].flatten(1).norm(dim=1)
                )
                rows.append(state(env.snapshot()[0])[:, :7])
        tr = torch.stack(rows)
        force = torch.stack(force)
        distance = ((tr[:, :, :3] - ref[1:, None, :3]) ** 2).sum(-1)
        angle = 1 - (tr[:, :, 3:7] * ref[1:, None, 3:7]).sum(-1).square()
        cost = distance + angle
        score = (
            cost.mean(0) + cost[-8:].mean(0) + 0.5 * ((force[80:112] > 5).sum(0) < 2)
        )
        print(
            "nominal",
            float(score.min()),
            int((score < 0.1).sum()),
            int((force.max(0).values > 5).sum()),
        )
        bank = torch.stack(fixed)
        top = score.topk(32, largest=False).indices
        candidates = bank[:, top]
        env.reset()
        rows = []
        for a in candidates:
            step(a.repeat_interleave(16, 0))
            rows.append(state(env.snapshot()[0])[:, :7])
        tr = torch.stack(rows)
        error = (
            (tr[:, :, :3] - ref[1:, None, :3]).square().sum(2)
            + 1
            - (tr[:, :, 3:7] * ref[1:, None, 3:7]).sum(-1).square()
        )
        robust = (error.mean(0) + error[-8:].mean(0)).view(32, -1)
        chosen = (robust.median(1).values + robust.min(1).values).argmin()
        print("chosen feedback parameters", grid[top[chosen]])
        env.reset()
        init = env.snapshot()
        metrics["projection_s"] = stamp() - projection_start
        evaluate(candidates[:, chosen].contiguous(), "projected")
        np.savez(
            folder / "bank.npz",
            candidates=candidates.cpu().numpy(),
            grid=grid[top].cpu().numpy(),
            cost=robust.cpu().numpy(),
        )
    if park:
        # Reconcile the nominal plan with the simulator, moving the frozen prefix forward.
        a = candidates[:, chosen].contiguous().clone()
        ref = ref.clone()
        ref[80:118, 2] += args.lift * torch.sin(
            torch.linspace(0, 3.14159265, 38, device=dev)
        )
        nominal()
        knots = 8
        dim = knots * 29
        eye = torch.eye(dim, device=dev)
        delta = torch.cat([eye.new_zeros((N - 2 * dim, dim)), eye, -eye])
        weight = tensor(
            [6] * 3
            + [4] * 4
            + [0.25] * 12
            + [0.13] * 17
            + [0.7] * 3
            + [0.16] * 3
            + [0.012] * 29
        )
        begin = stamp()
        for cmd in a[:54]:
            step(cmd)
        for first in range(54, T, 6):
            cp = env.snapshot()
            stop = min(T, first + args.lookahead)
            L = stop - first
            best = float("inf")
            damping = 0.05
            base = a[first:stop].clone()
            z = tensor(np.zeros(dim))
            for iteration in range(args.steps):
                h = (0.008, 0.003, 0.018)[iteration % 3]
                du = (z + delta * h).view(N, knots, 29)
                cmds = (
                    base[:, None]
                    + torch.nn.functional.interpolate(
                        du.transpose(1, 2), size=L, mode="linear", align_corners=True
                    ).permute(2, 0, 1)
                ).clamp(-5, 5)
                env.restore(*cp)
                errors = []
                for j, cmd in enumerate(cmds):
                    step(cmd)
                    if j % 2 == 1 or j == L - 1:
                        target = ref[first + j + 1]
                        current = align(state(env.snapshot()[0]), target)
                        errors.append((current - target) * weight)
                residual = finite(torch.cat(errors, 1))
                loss = float(residual[0].square().sum() + 0.01 * z.square().sum())
                if loss < best:
                    best = loss
                    kept = z
                    sol = cmds[:, 0].clone()
                    jac = (residual[-2 * dim : -dim] - residual[-dim:]) / (2 * h)
                    lhs = jac @ jac.T
                    rhs = -jac @ residual[0] - 0.01 * z
                    damping = max(0.003, damping * 0.5)
                else:
                    damping *= 3
                z = kept + torch.linalg.solve(lhs + damping * eye, rhs).clamp(-0.3, 0.3)
            a[first:stop] = sol
            env.restore(*cp)
            for cmd in sol[:6]:
                step(cmd)
            print(
                "repair",
                first,
                best,
                state(env.snapshot()[0])[0, :3].tolist(),
                stamp() - begin,
                flush=True,
            )
        metrics["repair_s"] = stamp() - begin
        env.reset()
        init = env.snapshot()
        evaluate(a, "repaired")
    metrics["total_s"] = stamp() - start
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "motion", choices=["G1JumpTurn90", "G1RightFlip", "vault", "wallflip"]
    )
    parser.add_argument("--length", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--seeds", type=Path, default=Path("assets/maneuver_seeds"))
    parser.add_argument("--refs", type=Path, default=Path("outputs/shooting/refs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--lookahead", type=int, default=18)
    parser.add_argument("--lift", type=float, default=0.0)
    args = parser.parse_args()
    park = args.motion in ("vault", "wallflip")
    if args.resume and not park:
        parser.error("Only parkour uses a projected trajectory")
    args.length = args.length or (2 if park else 3)
    args.iterations = args.iterations or (64 if park else 20)
    if min(args.length, args.iterations, args.steps, args.lookahead) < 1:
        parser.error("Positive lengths and iteration counts required")
    run(args)
