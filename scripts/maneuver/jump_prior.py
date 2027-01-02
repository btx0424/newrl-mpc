"""Rebuild the pooled G1Jump prior bit for bit from frozen demonstrations.

Searching for demonstrations (``collect.py``) is not reproducible: GPU physics sums
contact forces in a varying order. The search result is therefore frozen as start
states and actions, and replayed here with NewRL's deterministic physics.

- ``freeze`` extracts the start states and actions of a checkpointed G1Jump archive.
- ``build`` replays them, keeps the jumps that still succeed, and compares the result
  with the reference hash in the JSON file beside the frozen demonstrations.
- ``hash`` prints the content hash of archives, and with ``--reference`` checks them.
  File hashes differ between identical archives, so compare these instead.

The replay is exact only for the G1 model the demonstrations were frozen with. Cached
robot bundles are not rebuilt when their recipe changes, so ``build`` checks the model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer, rollout_row
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import G1Jump


MODEL_FIELDS = (
    'body_mass', 'body_com', 'body_inertia', 'joint_type', 'joint_parent', 'joint_child', 'joint_X_p', 'joint_X_c',
    'joint_axis', 'joint_armature', 'joint_friction', 'joint_damping', 'joint_stiffness', 'joint_limit_lower',
    'joint_limit_upper', 'joint_effort_limit', 'joint_velocity_limit', 'joint_target_ke', 'joint_target_kd',
    'shape_type', 'shape_body', 'shape_scale', 'shape_transform', 'shape_gap', 'shape_margin', 'shape_material_mu',
    'shape_material_mu_torsional', 'shape_material_mu_rolling',
)


def leaves(value, path=()):
    """Every leaf of nested mappings and sequences with its path, in a fixed order."""
    if hasattr(value, 'keys'):
        for key in sorted(value.keys()):
            yield from leaves(value[key], (*path, key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from leaves(item, (*path, index))
    else:
        yield path, value


def content_hash(path: Path) -> str:
    """SHA-256 over each leaf's path, dtype, shape and bytes."""
    digest = hashlib.sha256()
    for name, value in leaves(torch.load(path, map_location='cpu', weights_only=False)):
        if isinstance(value, torch.Tensor):
            header = [*name, str(value.dtype), list(value.shape)]
            data = value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        else:
            header, data = [*name, type(value).__name__], repr(value).encode()
        digest.update(json.dumps([header, len(data)]).encode() + b'\n' + data)
    return digest.hexdigest()


def check_hash(path: Path, reference: Path) -> None:
    found, expected = content_hash(path), json.loads(reference.read_text())['content_hash'][path.stem]
    if found != expected:
        raise SystemExit(f'{path} has content hash {found}, but {reference} expects {expected}')
    print(f'{path} matches {reference.name}')


def make_env(worlds: int) -> StatefulEnvironment:
    cfg = G1Jump()
    cfg.num_envs, cfg.deterministic = worlds, True
    # Record every field the rewards read, as collect.py does.
    cfg.output_physical_fields = tuple(sorted({
        field for group in cfg.mdp.rewards.values() for _, term in group.terms for field in term.physical_fields
    }))
    env = StatefulEnvironment(cfg)
    env.reset()
    return env


def model_fingerprint(env: StatefulEnvironment) -> str:
    """SHA-256 of one world's rigid bodies, joints and colliding shapes."""
    model, digest = env.model, hashlib.sha256()
    shapes = (model.shape_world.numpy() <= 0) & (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0)
    for name in MODEL_FIELDS:
        value = getattr(model, name).numpy()
        value = value[shapes] if name.startswith('shape_') else value[:len(value) // env.num_envs]
        digest.update(json.dumps([name, str(value.dtype), value.shape]).encode() + b'\n' + value.tobytes())
    return digest.hexdigest()


def freeze(archive: Path, output: Path) -> None:
    source = ReplayBuffer.from_rollout(archive)
    sim, mdp = source.checkpoint_rows[0]
    arrays = {'action': source.storage['action'][:source.filled],
              'second_joint_q': source.checkpoint_rows[1][0]['joint_q'],
              'robot_model': torch.tensor(list(bytes.fromhex(model_fingerprint(make_env(1)))), dtype=torch.uint8)}
    for group, state in (('sim', sim), ('mdp', mdp)):
        arrays |= {'/'.join((group, *map(str, name))): value for name, value in leaves(state)}
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, **{key: value.cpu().numpy() for key, value in arrays.items()})
    print(f'froze {source.num_envs} demonstrations of {source.filled} steps, {output.stat().st_size / 1e6:.2f} MB')


@torch.no_grad()
def build(frozen: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    with np.load(frozen, allow_pickle=False) as data:
        arrays = {key: torch.from_numpy(data[key]) for key in data.files}
    action, second, fingerprint = (arrays.pop(key) for key in ('action', 'second_joint_q', 'robot_model'))
    steps, worlds = action.shape[:2]
    env = make_env(worlds)
    if model_fingerprint(env) != bytes(fingerprint.tolist()).hex():
        raise SystemExit('This G1 model differs from the one the demonstrations were frozen with. Rebuild the '
                         'cached robot bundle, or collect and freeze new demonstrations.')
    states = {'sim': TensorDict({}, [worlds]), 'mdp': TensorDict({}, [worlds])}
    for key, value in arrays.items():
        group, *name = key.split('/')
        states[group][tuple(name)] = value
    sim, mdp, action = states['sim'].to(env.device), states['mdp'].to(env.device), action.to(env.device)
    carry = env.reset_to(sim, mdp)
    rows, ended = [], torch.zeros(worlds, dtype=torch.bool, device=env.device)
    for step in range(steps):
        before, memory = env.snapshot()
        decision = TensorDict({'action': action[step].contiguous()}, [worlds])
        after = env.step_(decision)['next']
        rows.append((rollout_row(carry, decision, after).cpu().clone(), before.cpu(), memory.cpu()))
        if step < steps - 1:
            ended |= after['done'][:, 0]
        carry = after
    error = float((rows[1][1]['joint_q'] - second).abs().max())
    print(f'largest joint position error after one step: {error:.2g}')
    kept = ((after['reward', 'task'][:, 0] > 0) & ~ended).cpu()
    if not kept.any():
        raise SystemExit('No demonstration succeeds on replay, so the simulator must differ from the original')
    replay = ReplayBuffer(steps, int(kept.sum()), 'cpu')
    for row, before, memory in rows:
        if replay.storage is None:
            replay.build(row[kept])
        replay.add_checkpoint(before[kept], memory[kept])
        replay.add(row[kept])
    output.parent.mkdir(parents=True, exist_ok=True)
    replay.save(output)
    turns = mdp['maneuver_target_rotation'][:, 0].cpu().rad2deg().round()
    by_turn = {int(turn): f'{int(kept[turns == turn].sum())}/{int((turns == turn).sum())}' for turn in turns.unique()}
    print(f'kept {int(kept.sum())}/{len(kept)} demonstrations, by turn in degrees {by_turn}')
    print(f'torch {torch.__version__}, warp {wp.__version__}, newton {newton.__version__}, {wp.get_device().name}')
    reference = frozen.with_suffix('.json')
    if reference.exists():
        check_hash(output, reference)
    else:
        print(content_hash(output), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, source in (('freeze', 'archive'), ('build', 'frozen')):
        command = commands.add_parser(name)
        command.add_argument(source, type=Path)
        command.add_argument('output', type=Path)
    command = commands.add_parser('hash')
    command.add_argument('archives', type=Path, nargs='+')
    command.add_argument('--reference', type=Path, help='JSON file with the expected hash of each archive name')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(args.archive, args.output)
    elif args.command == 'build':
        build(args.frozen, args.output)
    else:
        for path in args.archives:
            if args.reference:
                check_hash(path, args.reference)
            else:
                print(content_hash(path), path)
