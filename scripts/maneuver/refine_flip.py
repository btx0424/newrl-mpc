"""Refine a G1 flip seed so that it fits the action clamps and lands on the feet only.

A cross-entropy search over residual action knots, scored in the task's own
simulator. The seed only starts the search. Commands may first exceed the
clamps, by up to the seed's own range, and are tightened to them over the
first half of the rounds, so the search starts from a working flip. The result covers the flip and the
first part of the recovery; ``collect.py`` finds the remaining recovery.
"""
import argparse
from math import pi
from pathlib import Path
import time

import numpy as np
import torch
from tensordict import TensorDict

from collect import action_bounds
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import MANEUVER_TASKS


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('G1FrontFlip', 'G1RightFlip'))
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=150)
    p.add_argument('--worlds', type=int, default=4096)
    p.add_argument('--repeats', type=int, default=4, help='noisy resets per candidate')
    p.add_argument('--knots', type=int, default=24)
    p.add_argument('--sigma', type=float, default=.5)
    p.add_argument('--elite', type=int, default=48)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.worlds % a.repeats:
        p.error('worlds must be divisible by repeats')
    torch.manual_seed(a.seed)
    cfg = MANEUVER_TASKS[a.task]()
    cfg.num_envs = a.worlds
    cfg.output_physical_fields = (('robot', 'body_pose_w'), ('robot', 'joint_vel'), ('body_ground', 'loaded'))
    env = StatefulEnvironment(cfg)
    robot, goal = env.scene.entities['robot'], cfg.mdp.goal
    (base,), _ = robot.find_bodies(cfg.mdp.root_body)
    feet, _ = robot.find_bodies('(left|right)_ankle_roll_link')
    names = [x.split('/')[-1] for x in robot.joint_names]
    clip = np.load(a.initial)
    if list(clip['names']) != names:
        raise ValueError('Joint order mismatch')
    bound = action_bounds(cfg, names, env.device)
    nominal = torch.as_tensor(clip['actions'], device=env.device, dtype=torch.float32)
    seed_bound = bound.maximum(nominal.abs().amax(0))
    symmetric = a.task == 'G1FrontFlip'
    order = [names.index(n.replace('left_', 'right_') if n.startswith('left_') else n.replace('right_', 'left_'))
             for n in names]
    sign = torch.tensor([-1. if n.endswith(('_roll_joint', '_yaw_joint')) else 1. for n in names], device=env.device)

    def mirror(x):
        return .5 * (x + x[..., order] * sign) if symmetric else x

    nominal = mirror(nominal)
    steps, dim, candidates = len(nominal), env.action_dim, a.worlds // a.repeats

    def score(actions):
        """Return a dense score per world and whether the flip met every outcome."""
        start = env.reset()['physical_state', 'robot', 'body_pose_w']
        stance = start[:, base, :2] - start[:, feet, :2].mean(1)
        total = torch.zeros(a.worlds, device=env.device)
        alive = torch.ones(a.worlds, dtype=torch.bool, device=env.device)
        final = torch.zeros(a.worlds, device=env.device)
        previous = actions[:, 0]
        for t in range(steps):
            out = env.step_(TensorDict({'action': actions[:, t].contiguous()}, [a.worlds]))['next']
            state = env.mdp_state
            bodies = out['physical_state', 'robot', 'body_pose_w']
            pose = bodies[:, base]
            landed = state['maneuver_landed'][:, 0].float()
            x, y, z, w = pose[:, 3:7].unbind(-1)
            upright = 1 - 2 * (x.square() + y.square())
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
            xy = (pose[:, :2] - state['maneuver_origin'][:, :2]).norm(dim=-1)
            turn = (state['maneuver_rotation'][:, 0] - goal.rotation).abs()
            # Distance of the pelvis from its standing position over the feet.
            lean = (pose[:, :2] - bodies[:, feet, :2].mean(1) - stance).norm(dim=-1)
            # Recovery: stay upright, in place, balanced and facing forward, and rise out of a deep squat.
            reward = .05 * (state['maneuver_stable_steps'][:, 0] > 0) - landed * (
                .15 * (1 - upright) + .15 * xy + .3 * lean + .08 * yaw.abs() + .05 * turn + .15 * (.55 - pose[:, 2]).clamp_min(0))
            reward -= .0004 * (actions[:, t] - previous).square().sum(-1)
            previous = actions[:, t]
            contact = out['physical_state', 'body_ground', 'loaded'].flatten(1).any(-1)
            # Score the outcome at the first body contact, or at the end. Otherwise
            # the search learns to roll through the remaining rotation on the ground.
            now = alive & (contact | (t == steps - 1))
            velocity = out['physical_state', 'robot', 'joint_vel'].square().mean(-1).sqrt()
            outcome = (2 * (state['maneuver_height'][:, 0] / .2).clamp(max=1) + 2 * landed
                       - 3 * turn.clamp(max=2 * pi) - 4 * (pose[:, 2] - .77).abs().clamp(max=1)
                       - 2 * (1 - upright) - 15 * lean.clamp(max=.4)
                       - (.1 * velocity + out['observation', 'privileged'][:, :3].norm(dim=-1)).clamp(max=4))
            final = torch.where(now, outcome, final)
            total += torch.where(alive & ~contact, reward, -.3)
            alive &= ~contact
        stable = state['maneuver_stable_steps'][:, 0] >= 20
        return (total + final).nan_to_num(-1e3), stable & alive & (turn <= goal.rotation_tolerance)

    def expand(z, bound):
        residual = torch.nn.functional.interpolate(z.transpose(1, 2), size=steps, mode='linear', align_corners=True)
        return (nominal + mirror(residual.transpose(1, 2))).clamp(-bound, bound)

    mean = torch.zeros(a.knots, dim, device=env.device)
    std = torch.full_like(mean, a.sigma)
    best, best_score, started = mean.clone(), -float('inf'), time.monotonic()
    for i in range(a.rounds):
        tight = min(1., 2 * i / a.rounds)
        limit = torch.lerp(seed_bound, bound, tight)
        z = mean + std * torch.randn(candidates, a.knots, dim, device=env.device)
        z[0], z[1] = mean, best
        value, ok = score(expand(z, limit).repeat(a.repeats, 1, 1))
        value, rate = value.view(a.repeats, -1), ok.view(a.repeats, -1).float().mean(0)
        # Prefer sequences that survive the reset noise, not lucky ones.
        value = value.mean(0) - .5 * value.std(0) + 3 * rate
        top = value.topk(a.elite).indices
        if tight == 1 and value[top[0]] > best_score:
            best_score, best = float(value[top[0]]), z[top[0]].clone()
        mean = .3 * mean + .7 * z[top].mean(0)
        std = (.3 * std + .7 * z[top].std(0)).clamp_min(.03)
        if i % 10 == 0 or i == a.rounds - 1:
            print(f'round {i} best {best_score:.2f} mean {float(value[0]):.2f} success {float(rate.mean()):.2f} '
                  f'std {float(std.mean()):.3f} seconds {time.monotonic() - started:.0f}', flush=True)
    results = {}
    for label, z in (('mean', mean), ('best', best)):
        actions = expand(z[None], bound)
        value, ok = score(actions.expand(a.worlds, -1, -1))
        results[label] = (float(ok.float().mean()), float(value.mean()), actions[0])
        print(label, 'success', round(results[label][0], 3), 'score', round(results[label][1], 2), flush=True)
    _, _, actions = max(results.values(), key=lambda x: x[:2])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, actions=actions.cpu().numpy(), names=names)
    print('saved', a.out)


if __name__ == '__main__':
    main()
