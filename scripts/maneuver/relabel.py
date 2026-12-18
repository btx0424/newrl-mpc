"""Recompute maneuver rewards from native root poses and foot contacts on CPU."""
from pathlib import Path
import argparse

import torch
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer
from newrl.tasks.maneuver.configs import MANEUVER_TASKS
from newrl.tasks.maneuver.mdp import ManeuverObservation, _advance


def relabel(source, suffix):
    replay = ReplayBuffer.from_rollout(source)
    name = source.stem + suffix
    mdp = MANEUVER_TASKS[name]().mdp
    data = replay.storage
    n = data.size(1)
    assert replay.filled == mdp.goal.horizon == len(replay.checkpoint_rows)
    assert data['next', 'terminated'][-1].all() and not data['next', 'done'][:-1].any()
    # Synthetic physical state has just the root body, at index -1.
    reader = ManeuverObservation(mdp.goal, track_rise=mdp.track_rise)
    commands = []
    rewards = []
    extra = {}
    if mdp.track_rise:
        extra = {key: torch.zeros(n, 1) for key in ('maneuver_support_z', 'maneuver_rise')}
    for i, (_, memory) in enumerate(replay.checkpoint_rows):
        memory.update(extra)
        current = data['observation', 'command'][i]
        successor = data['next', 'observation', 'command'][i]
        assert current.shape == (n, 31)
        if i == 0:
            commands.append(torch.cat([current, *extra.values()], -1))
        torch.testing.assert_close(commands[-1][:, :31], current)
        physical = TensorDict({
            'robot': {'body_pose_w': successor[:, None, 6:13]},
            'feet_ground': {'loaded': data['next', 'observation', 'privileged'][i, :, 4:].bool()},
        }, [n])
        reward = mdp.compute_reward(physical, memory)
        torch.testing.assert_close(reward['task'], data['next', 'reward', 'task'][i])
        rewards.append(reward)
        state = memory.clone()
        state.update(_advance(physical, memory, 'robot', -1, 'feet_ground', mdp.goal))
        state['episode_step'] += 1
        commands.append(reader(physical, state))
        torch.testing.assert_close(commands[-1][:, :31], successor)
        extra = {key: state[key] for key in extra}
    commands = torch.stack(commands)
    data['observation', 'command'] = commands[:-1]
    data['next', 'observation', 'command'] = commands[1:]
    data['next', 'reward'] = torch.stack(rewards)
    output = source.with_name(name + '.pt')
    replay.save(output)
    check = ReplayBuffer.from_rollout(output)
    torch.testing.assert_close(check.storage, data)
    groups = tuple(mdp.rewards)
    check.compute_return(.99, lambda reward: torch.cat([reward[k] for k in groups], -1))
    for key in groups[1:]:
        r = check.storage['next', 'reward', key]
        if suffix == 'Sparse':
            assert not r[:-1].any() and (r[-1] == mdp.rewards[key].range[1]).all()
        else:
            assert r[:-1].any()
            assert check.storage['return_to_go'][0, :, groups.index(key)].abs().max() < 1e-5
    print(name, 'verified', n, 'rollouts', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('outputs/maneuver_priors'))
    parser.add_argument('--tasks', nargs='+', default=('AS2Maneuver', 'AS2ForwardJump', 'G1Maneuver', 'G1JumpTurn'))
    args = parser.parse_args()
    for task in args.tasks:
        for variant in ('Sparse', 'Shaped'):
            relabel(args.dir / (task + '.pt'), variant)
