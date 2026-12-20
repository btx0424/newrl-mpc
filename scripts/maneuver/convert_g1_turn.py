"""Convert an AnyMotion G1 jump-turn packet to a NewRL action seed."""
import argparse
import re
from pathlib import Path

import numpy as np

from newrl.assets.robots.g1 import g1_actuators
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import G1JumpTurn90, G1JumpTurn270


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('angle', type=int, choices=(90, 270))
    parser.add_argument('packet', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cfg = {90: G1JumpTurn90, 270: G1JumpTurn270}[args.angle]()
    cfg.num_envs = 1
    cfg.graph_capture = False
    cfg.compile_mdp = False
    env = StatefulEnvironment(cfg)
    env.reset()
    robot = env.scene.entities['robot']
    names = [name.split('/')[-1] for name in robot.joint_names]
    with np.load(args.packet) as packet:
        source_names = list(packet['joint_names'])
        indices = [source_names.index(name) for name in names]
        time = np.arange(cfg.mdp.goal.horizon) * cfg.sim_dt * cfg.substeps
        q = np.stack([np.interp(time, packet['time_s'], packet['joint_position'][:, i]) for i in indices], axis=1)
        qd = np.stack([np.interp(time, packet['time_s'], packet['joint_velocity'][:, i], right=0.) for i in indices], axis=1)
        torque = np.stack([np.interp(time, packet['time_s'], packet['joint_torque_ff'][:, i], right=0.) for i in indices], axis=1)
    groups = g1_actuators()

    def group(name):
        return next(g for g in groups if any(re.fullmatch(pattern, name) for pattern in g.joint_names))

    kp = np.array([group(name).stiffness for name in names])
    kd = np.array([group(name).damping for name in names])
    scale = np.array([0.25 * group(name).effort_limit / group(name).stiffness for name in names])
    nominal = robot.default_position[0].cpu().numpy()
    actions = (q + (torque + kd * qd) / kp - nominal) / scale
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, actions=actions.astype(np.float32), names=names)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
