# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cpu]"]
#
# [tool.uv.sources]
# robokit = { path = "../../robokit", editable = true }
# ///
"""Export robokit's G1 climb reference (examples/sim_mpc/03_g1_climb.py) to an npz.

Runs in robokit's environment:  uv run --with socksio scripts/export_robokit_climb.py [output.npz]

Saved arrays (50 Hz, padded by `pad` frames holding the last pose):
  joint_names        robot hinge joints, robokit order
  root_pose          [T, 7] pelvis XYZ + XYZW quaternion
  joint_pos          [T, 29]
  site_names         tracked sites (feet, palms)
  site_bodies        each site's parent body
  site_offsets       [S, 3] site position in its parent body frame
  site_pos           [T, S, 3] reference world positions of the sites
  obstacle_pose      [B, 7] static cuboid centres, XYZ + XYZW quaternion
  obstacle_half_extents [B, 3]
  num_frames         frames of the clip before padding
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import warp as wp

from robokit.assets import fetch
from robokit.assets.datasets import climb
from robokit.geom import MeshGeom, PlaneGeom, WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline, build_interaction_mesh_frame
from robokit.helpers.humanoid_retargeting.loaders import load_mocap_clip
from robokit.helpers.humanoid_retargeting.presets.g1_mocap import G1_HEIGHT, g1_mocap
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import matrix_to_quaternion

REPO, REVISION = "retarget/retarget_example", "8b0cdf2b24cc86d1c859050c5b0317ddbec59a63"
G1 = "processed/amass/unitree_g1/humanoid/sprint/scene.xml"
CLIP, START, FRAMES = "mocap_climb_seq_1", 84, 300
SITES = ("left_foot", "right_foot", "left_palm", "right_palm")
SIM_HZ, CLIP_HZ, PAD = 50, 30, 40


def xyzw(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/g1_climb_reference.npz")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # Retarget exactly as robokit's example does.
    clip = climb.sequence_dir(CLIP)
    robot = g1_mocap.load_robot()
    npy = str(next(clip.glob("*.npy")))
    T_world_human, _, scale = load_mocap_clip(npy, g1_mocap.human_joint_names, robot_height=G1_HEIGHT)
    T_world_human = T_world_human[:FRAMES]
    terrain = trimesh.load(str(clip / "multi_boxes.obj"), force="mesh")
    terrain.apply_scale(scale)
    points, _ = trimesh.sample.sample_surface_even(terrain, 100, seed=42)
    masks = np.array([0, 1], dtype=np.int32)
    world = WarpScene(1, device).add(MeshGeom([terrain], masks)).add(PlaneGeom(masks))
    retargeter = HumanoidRetargeterOnline(g1_mocap, robot=robot, scene=world, device=device)
    keys = [retargeter.human_joint_names.index(entry.human_joint) for entry in g1_mocap.link_mapping.values()]
    T_world_terrain = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    retargeter.interaction_task.set_frame(
        *build_interaction_mesh_frame(T_world_human[0, keys, :3], points, T_world_terrain)
    )
    retargeter.warmup(1)
    base = T_world_human[0, retargeter.human_joint_names.index(g1_mocap.human_root_name), :3]
    yaw = np.arctan2(*(points.mean(0)[:2] - base[:2])[::-1])
    T_world_base = np.array([*base, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
    retargeter.reset(wp.from_numpy(T_world_base[None], dtype=wp_vec7, device=device))
    retargeted = []
    for frame in T_world_human:
        retargeter.interaction_task.set_frame(*build_interaction_mesh_frame(frame[keys, :3], points, T_world_terrain))
        retargeted.append(retargeter.solve_numpy(frame[None])[0])

    # Static cuboids fit to each box mesh.
    centres, quats, halves = [], [], []
    for path in sorted(clip.glob("box_models/*.obj")):
        mesh = trimesh.load(str(path), force="mesh")
        mesh.apply_scale(scale)
        T_cuboid_world, extents = trimesh.bounds.oriented_bounds(mesh)
        T_world_cuboid = np.linalg.inv(T_cuboid_world)
        centres.append(T_world_cuboid[:3, 3])
        quats.append(matrix_to_quaternion(T_world_cuboid[:3, :3]))
        halves.append(np.asarray(extents) / 2)

    # Robokit's G1 model: joint order and the tracked sites.
    root = fetch([G1, "processed/amass/assets/robots/unitree_g1/**"], REVISION, REPO)
    model = mujoco.MjSpec.from_file(str(root / G1)).compile()
    hinges = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert model.nq == 36 and len(hinges) == 29, (model.nq, len(hinges))
    site_ids = [model.site(name).id for name in SITES]
    site_bodies = [model.body(model.site_bodyid[i]).name for i in site_ids]
    site_offsets = np.stack([model.site_pos[i] for i in site_ids])
    assert all(np.allclose(model.site_quat[i], [1, 0, 0, 0]) for i in site_ids)

    # Resample 30 -> 50 Hz from START with sign-consistent, renormalized quaternions; pad one horizon.
    ref = np.stack(retargeted)[START:].astype(np.float64)
    ref[1:, 3:7] *= np.cumprod(np.sign(np.sum(ref[1:, 3:7] * ref[:-1, 3:7], 1)))[:, None]
    t = np.arange(0, len(ref) - 1, CLIP_HZ / SIM_HZ)
    qpos = np.stack([np.interp(t, np.arange(len(ref)), c) for c in ref.T], 1)
    num_frames = len(qpos)
    qpos = np.r_[qpos, np.repeat(qpos[-1:], PAD, 0)]
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)

    data = mujoco.MjData(model)
    site_pos = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        site_pos.append(data.site_xpos[site_ids].copy())

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        joint_names=np.array(hinges),
        root_pose=np.c_[qpos[:, :3], xyzw(qpos[:, 3:7])].astype(np.float32),
        joint_pos=qpos[:, 7:36].astype(np.float32),
        site_names=np.array(SITES),
        site_bodies=np.array(site_bodies),
        site_offsets=site_offsets.astype(np.float32),
        site_pos=np.stack(site_pos).astype(np.float32),
        obstacle_pose=np.c_[np.stack(centres), xyzw(np.stack(quats))].astype(np.float32),
        obstacle_half_extents=np.stack(halves).astype(np.float32),
        num_frames=np.int64(num_frames),
        sim_hz=np.int64(SIM_HZ),
    )
    print(f"wrote {out}: {num_frames} frames (+{PAD} pad) at {SIM_HZ} Hz; sites on {site_bodies}")
    for c, h in zip(centres, halves):
        print(f"  box centre {np.round(c, 3)} half extents {np.round(h, 3)}")


if __name__ == "__main__":
    main()
