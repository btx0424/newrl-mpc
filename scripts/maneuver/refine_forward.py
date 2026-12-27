"""Refine a G1 forward-jump seed so that it lands at the goal on the feet only.

A cross-entropy search over left-right mirrored residual action knots, scored in
the task's own simulator. The result covers the jump and the first part of the
landing; ``collect.py`` finds the remaining recovery.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from tensordict import TensorDict

from collect import action_bounds
from newrl.core.env import StatefulEnvironment
from newrl.sensors import ContactSensorConfig
from newrl.tasks.maneuver.configs import G1JumpForward


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=150)
    p.add_argument('--worlds', type=int, default=4096)
    p.add_argument('--repeats', type=int, default=4, help='noisy resets per candidate')
    p.add_argument('--steps', type=int, default=130, help='scored steps; the last command is held after the seed')
    p.add_argument('--knots', type=int, default=24)
    p.add_argument('--sigma', type=float, default=.4)
    p.add_argument('--elite', type=int, default=48)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.worlds % a.repeats:
        p.error('worlds must be divisible by repeats')
    torch.manual_seed(a.seed)
    cfg = G1JumpForward()
    cfg.num_envs = a.worlds
    cfg.output_physical_fields = (('robot', 'body_pose_w'), ('body_ground', 'loaded'))
    cfg.sensors['body_ground'] = ContactSensorConfig('robot', r'(?!(left|right)_ankle_roll_link$).*')
    env = StatefulEnvironment(cfg)
    robot, goal = env.scene.entities['robot'], cfg.mdp.goal
    (base,), _ = robot.find_bodies(cfg.mdp.root_body)
    feet, _ = robot.find_bodies('(left|right)_ankle_roll_link')
    names = [x.split('/')[-1] for x in robot.joint_names]
    clip = np.load(a.initial)
    if list(clip['names']) != names:
        raise ValueError('Joint order mismatch')
    bound = action_bounds(cfg, names, env.device)
    nominal = torch.as_tensor(clip['actions'], device=env.device, dtype=torch.float32).clamp(-bound, bound)
    order = [names.index(n.replace('left_', 'right_') if n.startswith('left_') else n.replace('right_', 'left_'))
             for n in names]
    sign = torch.tensor([-1. if n.endswith(('_roll_joint', '_yaw_joint')) else 1. for n in names], device=env.device)

    def mirror(x):
        return .5 * (x + x[..., order] * sign)

    nominal = mirror(nominal)
    length, dim, candidates = len(nominal), env.action_dim, a.worlds // a.repeats
    target = torch.tensor(goal.displacement, device=env.device)

    def expand(z):
        residual = torch.nn.functional.interpolate(z.transpose(1, 2), size=length, mode='linear', align_corners=True)
        return (nominal + mirror(residual.transpose(1, 2))).clamp(-bound, bound)

    def score(actions):
        """Return a dense score per world and whether it landed at the goal and still stands."""
        start = env.reset()['physical_state', 'robot', 'body_pose_w']
        stance = start[:, base, :2] - start[:, feet, :2].mean(1)
        total = torch.zeros(a.worlds, device=env.device)
        alive = torch.ones(a.worlds, dtype=torch.bool, device=env.device)
        final = torch.zeros(a.worlds, device=env.device)
        previous = actions[:, 0]
        for t in range(a.steps):
            action = actions[:, min(t, length - 1)]
            out = env.step_(TensorDict({'action': action.contiguous()}, [a.worlds]))['next']
            state = env.mdp_state
            bodies = out['physical_state', 'robot', 'body_pose_w']
            pose = bodies[:, base]
            landed = state['maneuver_landed'][:, 0].float()
            x, y, z, w = pose[:, 3:7].unbind(-1)
            upright = 1 - 2 * (x.square() + y.square())
            yaw = state['maneuver_rotation'][:, 0].abs()
            off = (pose[:, :2] - state['maneuver_origin'][:, :2] - target).norm(dim=-1)
            # Distance of the pelvis from its standing position over the feet.
            lean = (pose[:, :2] - bodies[:, feet, :2].mean(1) - stance).norm(dim=-1)
            reward = .05 * (state['maneuver_stable_steps'][:, 0] > 0) - landed * (
                .15 * (1 - upright) + .15 * off.clamp(max=1) + .3 * lean + .08 * yaw
                + .15 * (.55 - pose[:, 2]).clamp_min(0))
            reward -= .0004 * (action - previous).square().sum(-1)
            previous = action
            contact = out['physical_state', 'body_ground', 'loaded'].flatten(1).any(-1)
            # Score the outcome at the first body contact, or at the end.
            now = alive & (contact | (t == a.steps - 1))
            miss = (state['maneuver_touchdown'] - target).norm(dim=-1)
            outcome = (2 * (state['maneuver_height'][:, 0] / goal.min_height).clamp(max=1) + 2 * landed
                       - 8 * torch.where(state['maneuver_landed'][:, 0], miss, 1.).clamp(max=1) - 3 * yaw.clamp(max=2)
                       - 4 * (pose[:, 2] - .75).abs().clamp(max=1) - 2 * (1 - upright) - 15 * lean.clamp(max=.4)
                       - out['observation', 'privileged'][:, :3].norm(dim=-1).clamp(max=4))
            final = torch.where(now, outcome, final)
            total += torch.where(alive & ~contact, reward, -.3)
            alive &= ~contact
        ok = (alive & state['maneuver_landed'][:, 0] & (miss <= goal.landing_radius)
              & (state['maneuver_stable_steps'][:, 0] >= 20) & (yaw <= goal.rotation_tolerance))
        return (total + final).nan_to_num(-1e3), ok

    mean = torch.zeros(a.knots, dim, device=env.device)
    std = torch.full_like(mean, a.sigma)
    best, best_score, started = mean.clone(), -float('inf'), time.monotonic()
    for i in range(a.rounds):
        z = mean + std * torch.randn(candidates, a.knots, dim, device=env.device)
        z[0], z[1] = mean, best
        value, ok = score(expand(z).repeat(a.repeats, 1, 1))
        value, rate = value.view(a.repeats, -1), ok.view(a.repeats, -1).float().mean(0)
        # Prefer sequences that survive the reset noise, not lucky ones.
        value = value.mean(0) - .5 * value.std(0) + 3 * rate
        top = value.topk(a.elite).indices
        if value[top[0]] > best_score:
            best_score, best = float(value[top[0]]), z[top[0]].clone()
        mean = .3 * mean + .7 * z[top].mean(0)
        std = (.3 * std + .7 * z[top].std(0)).clamp_min(.03)
        if i % 10 == 0 or i == a.rounds - 1:
            state = env.mdp_state
            print(f'round {i} best {best_score:.2f} success {float(rate.mean()):.2f} std {float(std.mean()):.3f} '
                  f'touchdown-x {float(state["maneuver_touchdown"][:, 0].mean()):.2f} seconds {time.monotonic() - started:.0f}', flush=True)
    actions = expand(best[None])[0]
    value, ok = score(actions.expand(a.worlds, -1, -1))
    state = env.mdp_state
    print('best success', round(float(ok.float().mean()), 3), 'score', round(float(value.mean()), 2),
          'touchdown', state['maneuver_touchdown'].mean(0).tolist(), 'yaw', float(state['maneuver_rotation'].mean()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, actions=actions.cpu().numpy(), names=names)
    print('saved', a.out)


if __name__ == '__main__':
    main()
