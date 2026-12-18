"""Validate task replay checkpoints against their recorded transitions."""
import argparse
from pathlib import Path
import torch
from tensordict import TensorDict
from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import MANEUVER_TASKS

p = argparse.ArgumentParser()
p.add_argument('task', choices=MANEUVER_TASKS)
p.add_argument('--archive', type=Path)
p.add_argument('--dir', type=Path, default=Path('outputs/maneuver_priors'))
a = p.parse_args()
path = a.archive or a.dir / (a.task + '.pt')
buf = ReplayBuffer.from_rollout(path)
cfg = MANEUVER_TASKS[a.task](); cfg.num_envs = 1; cfg.graph_capture=False; cfg.compile_mdp=False
env = StatefulEnvironment(cfg); env.reset()
for step in (0, buf.filled//2, buf.filled-1):
    sim, mdp = buf.checkpoint_rows[step]
    out = env.reset_to(sim[:1].to(env.device), mdp[:1].to(env.device))
    stored = buf.storage[step, :1]
    torch.testing.assert_close(out['observation'], stored['observation'].to(env.device), atol=2e-3, rtol=2e-3)
    result = env.step_(TensorDict({'action':stored['action'].to(env.device)},[1]))['next']
    torch.testing.assert_close(result['observation'], stored['next','observation'].to(env.device), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(result['reward'], stored['next','reward'].to(env.device), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(result['done'], stored['next','done'].to(env.device))
    print(a.task, 'checkpoint', step, 'verified', flush=True)
