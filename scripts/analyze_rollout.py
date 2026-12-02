"""Per-second tracking breakdown of carry.py rollouts against the reference.

  .venv/bin/python scripts/analyze_rollout.py outputs/a.npz [outputs/b.npz ...]

Pelvis: world position error. Box-in-pelvis: box position error expressed
relative to the pelvis (separates "the robot lags" from "the hands lost the box").
Heading: pelvis yaw error.
"""

import sys

import numpy as np

from newrl_mpc.tasks import REFERENCE, load_reference


def yaw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, w = -q[:, :3], q[:, 3:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


ref = load_reference(str(REFERENCE))
for path in sys.argv[1:]:
    poses = np.load(path)["poses"]
    n = len(poses)
    root, box = ref["root_pose"][:n], ref["box_pose"][:n]
    pelvis = np.linalg.norm(poses[:, :3] - root[:, :3], axis=1)
    rel_sim = rotate_inverse(poses[:, 3:7], poses[:, 7:10] - poses[:, :3])
    rel_ref = rotate_inverse(root[:, 3:7], box[:, :3] - root[:, :3])
    box_in_pelvis = np.linalg.norm(rel_sim - rel_ref, axis=1)
    heading = np.degrees(np.abs((yaw(poses[:, 3:7]) - yaw(root[:, 3:7]) + np.pi) % (2 * np.pi) - np.pi))
    print(f"== {path}")
    print("  sec   pelvis(cm)  box-in-pelvis(cm)  heading(deg)  pelvis z sim/ref  box z sim/ref")
    for s in range(0, n, 50):
        e = min(s + 50, n)
        print(f"  {s / 50:3.0f}-{e / 50:3.1f} {100 * pelvis[s:e].mean():9.1f} {100 * box_in_pelvis[s:e].mean():14.1f}"
              f" {heading[s:e].mean():13.1f}     {poses[e - 1, 2]:.2f}/{root[e - 1, 2]:.2f}"
              f"       {poses[e - 1, 9]:.2f}/{box[e - 1, 2]:.2f}")
