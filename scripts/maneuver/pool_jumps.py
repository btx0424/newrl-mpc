"""Re-express checkpointed jump priors under another maneuver task and pool them.

Demonstrations keep their physics and actions. The command each was collected at
becomes the new task's sampled command, task memory and command observations are
recomputed under its success criteria, and trajectories that no longer succeed
are dropped. Training recomputes the rewards when it loads the prior.
"""
import argparse
import json
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.algos.common.prior import load_prior
from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import MANEUVER_TASKS
from newrl.tasks.maneuver.mdp import ManeuverObservation, _advance, maneuver_success


def convert(path: Path, env: StatefulEnvironment) -> tuple[list, list, torch.Tensor, torch.Tensor]:
    """Rows, checkpoints and per-world success and command of one archive under ``env``'s task."""
    mdp, goal = env.mdp, env.mdp.goal
    (body,), _ = env.scene.entities[mdp.entity].find_bodies(mdp.root_body)
    source = ReplayBuffer.from_rollout(path)
    data, steps, worlds = source.storage, source.filled, source.num_envs
    if len(source.checkpoint_rows) != steps:
        raise ValueError(f'{path} has no checkpoint per step')
    # Command observations hold the displacement, then the rotation axis and target.
    start = data['observation', 'command'][0]
    displacement, rotation = start[:, :2].clone(), start[:, 5:6].clone()
    nominal = torch.tensor(goal.displacement)
    if not mdp.samples_displacement and not torch.allclose(displacement, nominal.expand_as(displacement)):
        raise ValueError(f'{path} commands a displacement that the task does not sample')
    if mdp.rotation_range is None and not torch.allclose(rotation, torch.full_like(rotation, goal.rotation)):
        raise ValueError(f'{path} commands a rotation that the task does not sample')

    state = source.checkpoint_rows[0][1].clone()
    if mdp.samples_displacement:
        state['maneuver_target_displacement'] = displacement
    if mdp.rotation_range is not None:
        state['maneuver_target_rotation'] = rotation
        state['maneuver_touchdown_rotation'] = torch.zeros_like(rotation)
    state['maneuver_stable_steps'] = torch.zeros_like(state['maneuver_stable_steps'])

    observe = ManeuverObservation(goal, body=mdp.root_body, track_rise=mdp.track_rise, _index=0)

    def command(stored, memory):
        pose = stored[:, None, 6:13]
        return observe(TensorDict({'robot': {'body_pose_w': pose}}, [worlds]), memory)

    keys = set(env.mdp_state.keys())
    reward = TensorDict({name: torch.zeros(worlds, len(group.terms)) for name, group in mdp.rewards.items()}, [worlds])
    rows, checkpoints = [], []
    for step in range(steps):
        row = data[step]
        sim, stored = source.checkpoint_rows[step]
        for key in ('maneuver_takeoff', 'maneuver_landed', 'maneuver_touchdown', 'maneuver_rotation',
                    'maneuver_height', 'maneuver_origin'):
            torch.testing.assert_close(state[key], stored[key], atol=1e-4, rtol=1e-4, msg=f'{path} {step} {key}')
        memory = stored.clone()
        for key, value in state.items():
            if key.startswith('maneuver_'):
                memory[key] = value
        memory = memory.select(*(key for key in memory.keys() if key in keys))
        physical = row['next', 'physical_state']
        successor = state.clone()
        successor.update(_advance(physical, state, mdp.entity, body, mdp.sensor, goal))
        successor['episode_step'] = stored['episode_step'] + 1

        physical = TensorDict({}, [worlds])
        for key in mdp.reward_fields:
            physical[key] = row['next', 'physical_state'][key]
        observation, following = row['observation'].clone(), row['next', 'observation'].clone()
        observation['command'] = command(row['observation', 'command'], state)
        following['command'] = command(row['next', 'observation', 'command'], successor)
        rows.append(TensorDict({
            'observation': observation, 'mdp_state': row['mdp_state'].select('episode_step'),
            'action': row['action'],
            'next': TensorDict({'observation': following, 'reward': reward.clone(), 'physical_state': physical,
                                'terminated': row['next', 'terminated'], 'done': row['next', 'done']}, [worlds]),
        }, [worlds]))
        checkpoints.append((sim, memory))
        state = successor
    success = maneuver_success(state, goal)[:, 0]
    return rows, checkpoints, success, torch.cat((displacement, rotation), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=MANEUVER_TASKS)
    parser.add_argument('output', type=Path)
    parser.add_argument('inputs', type=Path, nargs='+')
    args = parser.parse_args()
    cfg = MANEUVER_TASKS[args.task]()
    cfg.num_envs = 1
    env = StatefulEnvironment(cfg)
    env.reset()

    shards, sources = [], []
    for path in args.inputs:
        rows, checkpoints, success, commands = convert(path, env)
        ids = success.nonzero(as_tuple=True)[0]
        print(f'{path}: {len(ids)} of {len(success)} trajectories succeed under {args.task}', flush=True)
        if not len(ids):
            raise RuntimeError(f'No trajectory of {path} succeeds under {args.task}')
        shards.append((rows, checkpoints, ids))
        sources.append({'path': str(path), 'trajectories': len(ids), 'of': len(success),
                        'commands_xy_turn': torch.unique(commands[ids].round(decimals=4), dim=0).tolist()})
    steps = {len(rows) for rows, _, _ in shards}
    if len(steps) != 1:
        raise ValueError(f'Archives differ in length: {sorted(steps)}')
    steps = steps.pop()
    replay = ReplayBuffer(steps, sum(len(ids) for _, _, ids in shards), 'cpu')
    for step in range(steps):
        row = torch.cat([rows[step][ids] for rows, _, ids in shards], 0)
        if step == 0:
            replay.build(row)
        replay.add_checkpoint(*(torch.cat([checkpoints[step][k][ids] for _, checkpoints, ids in shards], 0)
                                for k in (0, 1)))
        replay.add(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    replay.save(args.output)

    # Load as training does, which scores every transition with the task's rewards.
    prior = load_prior(args.output, env)
    reward = prior.storage['next', 'reward']
    assert (reward['task'][-1] > 0).all() and not reward['task'][:-1].any()
    returns = {name: round(float(value.sum((0, 2)).mean()), 2) for name, value in reward.items()}
    args.output.with_suffix('.sources.json').write_text(json.dumps(
        {'task': args.task, 'sources': sources, 'mean_episode_reward': returns}, indent=2) + '\n')
    print(f'saved {args.output}: {replay.num_envs} trajectories, mean episode reward {returns}', flush=True)


if __name__ == '__main__':
    main()
