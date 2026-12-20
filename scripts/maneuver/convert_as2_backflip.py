"""Convert an AnyMotion AS2 Q2Q_back360 packet to a NewRL action seed."""
import argparse
from pathlib import Path

import numpy as np
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import AS2Backflip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('packet', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
cfg = AS2Backflip()
cfg.num_envs = 1
cfg.graph_capture = False
cfg.compile_mdp = False
env = StatefulEnvironment(cfg)
env.reset()
robot = env.scene.entities['robot']
names = [name.split('/')[-1] for name in robot.joint_names]
with np.load(args.packet) as packet:
    source = list(packet['joint_names'])
    indices = [source.index(name) for name in names]
    time = np.arange(cfg.mdp.goal.horizon) * cfg.sim_dt * cfg.substeps
    q = np.stack([np.interp(time, packet['time_s'], packet['joint_position'][:, i]) for i in indices], axis=1)
    qd = np.stack([np.interp(time, packet['time_s'], packet['joint_velocity'][:, i], right=0.) for i in indices], axis=1)
    torque = np.stack([np.interp(time, packet['time_s'], packet['joint_torque_ff'][:, i], right=0.) for i in indices], axis=1)
nominal = robot.default_position[0].cpu().numpy()
# AS2's NewRL drives have kp=60, kd=1.5 and command offsets scaled by 0.4.
actions = (q + (torque + 1.5 * qd) / 60. - nominal) / 0.4
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.output, actions=actions.astype(np.float32), names=names)
print(f'Saved {args.output}')
