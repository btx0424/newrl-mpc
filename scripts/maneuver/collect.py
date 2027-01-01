"""Shoot task-driven actions, then save native checkpointed maneuver replay."""
import argparse
import json
from math import inf, radians
import re
from pathlib import Path
import time

import numpy as np
import torch
from tensordict import TensorDict
from newrl.algos.common.replay import ReplayBuffer, rollout_row
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.mdp import rotation_error
from newrl.tasks.maneuver.configs import MANEUVER_TASKS, AS2Maneuver, AS2ForwardJump, AS2Backflip, G1Maneuver, G1FrontFlip, G1RightFlip, G1JumpTurn, G1JumpTurn90, G1JumpTurn270, G1JumpForward

TASKS = {'AS2Backflip': (AS2Backflip, 'Q2Q_back360'), 'AS2Maneuver': (AS2Maneuver, 'Q2Q_jump'), 'AS2ForwardJump': (AS2ForwardJump, 'forward'),
         'G1JumpTurn90': (G1JumpTurn90, 'stand_jump_yaw90'), 'G1JumpTurn270': (G1JumpTurn270, 'stand_jump_yaw270'),
         'G1FrontFlip': (G1FrontFlip, 'stand_front360'), 'G1RightFlip': (G1RightFlip, 'stand_right360'),
         'G1JumpForward': (G1JumpForward, 'stand_jump'),
         'G1Maneuver': (G1Maneuver, 'stand_jump'), 'G1JumpTurn': (G1JumpTurn, 'stand_jump_yaw180')}


def _hold_last(actions: torch.Tensor, steps: int) -> torch.Tensor:
    """Repeat the final command so a short seed covers the full episode."""
    if actions.shape[-2] == steps:
        return actions
    if actions.shape[-2] > steps:
        raise ValueError('Action sequence is longer than the task horizon')
    tail = actions[..., -1:, :].expand(*actions.shape[:-2], steps - actions.shape[-2], actions.shape[-1])
    return torch.cat((actions, tail), dim=-2)


def _settle(actions: torch.Tensor, stance: torch.Tensor, steps: int, blend: int = 40) -> torch.Tensor:
    """Ease the final command into the standing stance, which balances better than a landing pose."""
    ramp = torch.arange(1, steps - len(actions) + 1, device=actions.device).div(blend).clamp(max=1)
    ramp = (3 * ramp.square() - 2 * ramp.pow(3))[:, None]
    return torch.cat((actions, torch.lerp(actions[-1:], stance, ramp)))


def action_bounds(cfg, names, device):
    """Per-channel policy-action bounds: the task's joint clamps, at most the seed range of 5."""
    (action,) = cfg.mdp.actions.values()
    spec = action.clamp
    if spec is None or not isinstance(spec, dict):
        bounds = [inf if spec is None else float(spec)] * len(names)
    else:
        bounds = [next((float(v) for k, v in spec.items() if re.fullmatch(k, name)), inf) for name in names]
    return torch.tensor(bounds, device=device).clamp(max=5.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=TASKS)
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--initial', type=Path, default=None)
    p.add_argument('--worlds', type=int, default=512)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--out', type=Path, default=Path('outputs/maneuver_priors'))
    p.add_argument('--elite', type=int, default=16)
    p.add_argument('--full-turn', type=float, metavar='DEGREES',
                   help='Use the full-range sparse task pinned to this angle with the selected G1 seed')
    a = p.parse_args()
    if a.worlds < 32 or a.worlds % 4: raise ValueError('worlds must be at least 32 and divisible by 4')
    if a.rounds < 0 or a.elite < 1: raise ValueError('rounds must be nonnegative and elite must be positive')
    torch.manual_seed(a.seed)
    factory, _ = TASKS[a.task]
    cfg = factory(); cfg.num_envs = a.worlds
    if a.full_turn is not None:
        if not a.task.startswith('G1JumpTurn') or not 0 <= a.full_turn <= 360:
            p.error('--full-turn requires a G1JumpTurn seed and 0 to 360 degrees')
        cfg = MANEUVER_TASKS['G1JumpTurnFullSparse']()
        cfg.num_envs = a.worlds
        cfg.mdp.rotation_range = (radians(a.full_turn),) * 2
    elif cfg.mdp.rotation_range is not None:
        # The bundled open-loop turn targets the nominal half-turn.
        cfg.mdp.rotation_range = (cfg.mdp.goal.rotation,) * 2
    # Keep the true successor, including last-substep torque, even on ending steps.
    cfg.output_physical_fields = tuple(sorted({
        field for group in cfg.mdp.rewards.values() for _, term in group.terms
        for field in term.physical_fields
    }))
    env = StatefulEnvironment(cfg)
    robot = env.scene.entities['robot']
    (base,), _ = robot.find_bodies(cfg.mdp.root_body)
    goal = cfg.mdp.goal
    clip = np.load(a.initial or Path(__file__).resolve().parents[2] / 'assets' / 'maneuver_seeds' / (a.task + '_actions.npz'))
    names = [x.split('/')[-1] for x in robot.joint_names]
    if list(clip['names']) != names: raise ValueError('Joint order mismatch')
    # Store exactly what the environment executes: clip to its action clamps.
    bound = action_bounds(cfg, names, env.device)
    nominal = torch.as_tensor(clip['actions'], device=env.device).clamp(-bound, bound)
    if not 0 < len(nominal) <= goal.horizon:
        raise ValueError('Action horizon mismatch')
    if len(nominal) != goal.horizon and not a.task.startswith(('G1Jump', 'G1FrontFlip', 'G1RightFlip')):
        raise ValueError('Action horizon mismatch')
    # Jump and flip seeds cover the flight. Hold the last action to initialize the
    # recovery tail, then let shooting adjust the full horizon.
    seed_steps = len(nominal)
    if seed_steps < goal.horizon:
        if a.task.startswith('G1Jump'):
            nominal = _hold_last(nominal[None], goal.horizon)[0]
        else:
            # Mean reset pose, expressed as the policy action that commands it.
            offset = torch.stack(env.mdp._reset_bounds).mean(0)[3:3 + len(names)]
            scale = torch.tensor([channel.scale for channel in env.scene.actions.channels], device=env.device)
            nominal = _settle(nominal, offset / scale, goal.horizon)
    n, dim, horizon = a.worlds, env.action_dim, goal.horizon
    repeats, candidates, knots = 4, n // 4, 20
    env.reset(); start = env.snapshot()
    target = torch.tensor(goal.displacement, device=env.device)
    def rollout(actions, collect=False):
        env.restore(*start)
        records = []
        ended = torch.zeros(n, device=env.device, dtype=torch.bool)
        last_out = None
        for step in range(horizon):
            if collect:
                sim, memory = env.snapshot()
                carry = last_out if last_out is not None else initial
            decision = TensorDict({'action': actions[:, step]}, batch_size=[n])
            out = env.step_(decision)['next']
            if step < horizon - 1:
                ended |= out['done'][:, 0]
            if collect:
                records.append((sim, memory, rollout_row(carry, decision, out).clone()))
            last_out = out
        mem = env.mdp_state
        pose = out['physical_state', 'robot', 'body_pose_w'][:, base]
        current = pose[:, :2] - mem['maneuver_origin'][:, :2]
        td = (mem['maneuver_touchdown'] - target).norm(dim=-1)
        finish = (current - target).norm(dim=-1)
        rotation = rotation_error(mem, goal)[:, 0]
        upright = 1 - 2 * pose[:, 3:5].square().sum(-1)
        airborne = (mem['maneuver_max_air'][:, 0].float() / goal.min_air_steps).clamp(max=1)
        height = (mem['maneuver_height'][:, 0] / goal.min_height).clamp(max=1)
        landed = mem['maneuver_landed'][:, 0].float()
        stable = (mem['maneuver_stable_steps'][:, 0].float() / goal.stable_steps).clamp(max=1)
        success = (out['reward', 'task'][:, 0] > 0) & ~ended
        # Auxiliary shooting score uses the same task outcome quantities.
        score = (10*success.float() + 2*airborne + 2*height + 2*landed + 3*stable
                 - 5*td - 4*finish - 1.5*rotation - 2*(1-upright).clamp_min(0))
        return score, success, (td, finish, rotation, airborne, height, stable), records
    initial = env.reset(); start = env.snapshot()
    center = torch.zeros((1, knots, dim), device=env.device)
    best = center.clone(); best_quality = float('-inf')
    started = time.monotonic()
    rounds = a.rounds if seed_steps == horizon else 0
    for i in range(rounds):
        sigma = max(.04, .55 * .965**i)
        z = center + sigma*torch.randn(candidates, knots, dim, device=env.device)
        z[0] = best[0]
        residual = torch.nn.functional.interpolate(z.transpose(1,2), size=horizon, mode='linear', align_corners=True).transpose(1,2)
        controls = (nominal[None]+residual).clamp(-bound, bound)
        score, ok, metrics, _ = rollout(controls.repeat(repeats,1,1))
        quality = score.reshape(repeats,candidates).mean(0)
        k = min(a.elite,candidates)
        top = quality.topk(k).indices
        if quality[top[0]] > best_quality:
            best_quality = float(quality[top[0]])
            best = z[top[:1]].clone()
        center = .5*center + .5*z[top].mean(0,keepdim=True)
        if i % 10 == 0 or i == a.rounds-1:
            print('round',i,'best',round(best_quality,3),'successes',int(ok.sum()),'seconds',round(time.monotonic()-started,1),flush=True)
    residual = torch.nn.functional.interpolate(best.transpose(1,2), size=horizon, mode='linear', align_corners=True).transpose(1,2)
    actions = (nominal[None]+residual).clamp(-bound, bound)
    # Fresh task resets, independent from the search initial states.
    initial = env.reset(); start = env.snapshot()
    if seed_steps < horizon:
        from recovery import optimize_recovery
        actions = optimize_recovery(env, nominal, base, bound, block=2 if a.task == "G1JumpTurn90" else 3, candidates=16)
    score, success, metrics, records = rollout(actions.expand(n,-1,-1), True)
    ids = success.nonzero(as_tuple=True)[0]
    print('evaluation successes',len(ids),'of',n,flush=True)
    minimum = 1 if seed_steps < horizon else 32
    if len(ids) < minimum:
        raise RuntimeError(f"Need at least {minimum} successful trials to archive")
    ids = ids[:32]
    replay = ReplayBuffer(horizon, len(ids), 'cpu')
    for sim, memory, row in records:
        row = row[ids]
        if replay.storage is None: replay.build(row)
        replay.add_checkpoint(sim[ids], memory[ids]); replay.add(row)
    a.out.mkdir(parents=True, exist_ok=True)
    output = a.out / (cfg.name + '.pt')
    replay.save(output)
    loaded = ReplayBuffer.from_rollout(output)
    assert len(loaded.checkpoint_rows) == horizon
    assert loaded.storage['next','terminated'][-1].all()
    assert (loaded.storage['next','reward','task'][-1] > 0).all()
    assert not loaded.storage['next','done'][:-1].any()
    for key,value in loaded.storage['observation'].items():
        torch.testing.assert_close(value[1:],loaded.storage['next','observation',key][:-1])
    np.savez(a.out / (a.task + '_actions.npz'), actions=actions.expand(n,-1,-1)[ids[0]].cpu().numpy(), names=names)
    (a.out / (a.task + '_summary.json')).write_text(json.dumps({'partial':False,'steps':horizon,'episode_steps':goal.horizon,'seed_steps':seed_steps,'successes':int(success.sum()),'trials':n,'full_turn':a.full_turn,'seconds':time.monotonic()-started,'seed':a.seed,'rounds':rounds,'seed_actions':str(a.initial or 'bundled/'+a.task+'_actions.npz')},indent=2))
    print('saved',output,flush=True)

if __name__ == '__main__': main()
