# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cpu]"]
#
# [tool.uv.sources]
# robokit = { path = "../../robokit", editable = true }
# ///
"""Export robokit's G1 box-carry reference (examples/sim_mpc/04_g1_carry.py) to an npz.

Runs in robokit's environment:  uv run scripts/export_robokit_carry.py [output.npz]

Saved arrays (50 Hz, padded by `pad` frames holding the last pose):
  joint_names        robot hinge joints, robokit order
  root_pose          [T, 7] pelvis XYZ + XYZW quaternion
  joint_pos          [T, 29]
  box_pose           [T, 7] box *cuboid centre* XYZ + XYZW quaternion
  box_half_extents   [3]
  box_mass           scalar
  num_frames         frames of the clip before padding
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import warp as wp

from robokit.assets import fetch
from robokit.assets.datasets import omomo
from robokit.geom import MeshGeom, PlaneGeom, WarpScene
from robokit.helpers.humanoid_retargeting import HumanoidRetargeterOnline, build_interaction_mesh_frame
from robokit.helpers.humanoid_retargeting.loaders import load_omomo_clip
from robokit.helpers.humanoid_retargeting.presets.g1_smplh import G1_HEIGHT, g1_smplh
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import matrix_to_quaternion, quaternion_to_matrix

REPO, REVISION = "retarget/retarget_example", "8b0cdf2b24cc86d1c859050c5b0317ddbec59a63"
G1 = "processed/amass/unitree_g1/humanoid/sprint/scene.xml"
SUBJECT, OBJECT = "sub3", "largebox"
CLIP = f"{SUBJECT}_{OBJECT}_003"
SIM_HZ, CLIP_HZ, PAD, BOX_MASS = 50, 30, 40, 1.0


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/g1_carry_reference.npz")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"

    # Retarget exactly as robokit's example does.
    robot = g1_smplh.load_robot()
    clip = str(omomo.clip_path(CLIP)), str(omomo.height_dict_path()), SUBJECT, g1_smplh.human_joint_names
    T_world_human, T_world_object_vec7, _, _ = load_omomo_clip(*clip, robot_height=G1_HEIGHT)
    box = trimesh.load(str(omomo.mesh_path(OBJECT)), force="mesh")
    points, _ = trimesh.sample.sample_surface_even(box, 100, seed=42)
    T_world_object = np.tile(np.eye(4, dtype=np.float32), (len(T_world_object_vec7), 1, 1))
    T_world_object[:, :3, :3] = quaternion_to_matrix(T_world_object_vec7[:, 3:])
    T_world_object[:, :3, 3] = T_world_object_vec7[:, :3]
    poses = wp.from_numpy(T_world_object[:1], dtype=wp.mat44, device=device)
    object_geom = MeshGeom([box], np.array([0, 1], dtype=np.int32), poses=poses)
    world = WarpScene(1, device).add(object_geom).add(PlaneGeom(np.array([0, 1], dtype=np.int32)))
    retargeter = HumanoidRetargeterOnline(g1_smplh, robot=robot, scene=world, device=device)
    keys = [retargeter.human_joint_names.index(entry.human_joint) for entry in g1_smplh.link_mapping.values()]
    retargeter.interaction_task.set_frame(
        *build_interaction_mesh_frame(T_world_human[0, keys, :3], points, T_world_object_vec7[0])
    )
    retargeter.warmup(1)
    base = T_world_human[0, retargeter.human_joint_names.index(g1_smplh.human_root_name), :3]
    yaw = np.arctan2(*(T_world_object_vec7[0, :2] - base[:2])[::-1])
    T_world_base = np.array([*base, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
    retargeter.reset(wp.from_numpy(T_world_base[None], dtype=wp_vec7, device=device))
    retargeted = []
    for i in range(len(T_world_human)):
        object_geom.update(poses=wp.from_numpy(T_world_object[i : i + 1], dtype=wp.mat44, device=device))
        retargeter.interaction_task.set_frame(
            *build_interaction_mesh_frame(T_world_human[i, keys, :3], points, T_world_object_vec7[i])
        )
        retargeted.append(retargeter.solve_numpy(T_world_human[i : i + 1])[0])

    # Joint names from the scene the robokit example simulates.
    root = fetch([G1, "processed/amass/assets/robots/unitree_g1/**"], REVISION, REPO)
    model = mujoco.MjSpec.from_file(str(root / G1)).compile()
    hinges = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert model.nq == 36 and len(hinges) == 29, (model.nq, len(hinges))

    # Resample 30 -> 50 Hz with sign-consistent, renormalized quaternions; pad one horizon.
    ref = np.c_[np.stack(retargeted), T_world_object_vec7].astype(np.float64)
    for a in (3, 39):
        ref[1:, a : a + 4] *= np.cumprod(np.sign(np.sum(ref[1:, a : a + 4] * ref[:-1, a : a + 4], 1)))[:, None]
    t = np.arange(0, len(ref) - 1, CLIP_HZ / SIM_HZ)
    qpos = np.stack([np.interp(t, np.arange(len(ref)), c) for c in ref.T], 1)
    num_frames = len(qpos)
    qpos = np.r_[qpos, np.repeat(qpos[-1:], PAD, 0)]
    for a in (3, 39):
        qpos[:, a : a + 4] /= np.linalg.norm(qpos[:, a : a + 4], axis=1, keepdims=True)

    # The box body sits at the cuboid centre: T_world_cuboid = T_world_object @ T_object_cuboid.
    T_cuboid_object, extents = trimesh.bounds.oriented_bounds(box)
    T_object_cuboid = np.linalg.inv(T_cuboid_object)
    T_wo = np.tile(np.eye(4), (len(qpos), 1, 1))
    T_wo[:, :3, :3] = quaternion_to_matrix(qpos[:, 39:43])
    T_wo[:, :3, 3] = qpos[:, 36:39]
    T_wc = T_wo @ T_object_cuboid
    box_wxyz = matrix_to_quaternion(T_wc[:, :3, :3])

    def xyzw(q: np.ndarray) -> np.ndarray:
        return np.concatenate([q[:, 1:], q[:, :1]], axis=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        joint_names=np.array(hinges),
        root_pose=np.c_[qpos[:, :3], xyzw(qpos[:, 3:7])].astype(np.float32),
        joint_pos=qpos[:, 7:36].astype(np.float32),
        box_pose=np.c_[T_wc[:, :3, 3], xyzw(box_wxyz)].astype(np.float32),
        box_half_extents=(np.asarray(extents) / 2).astype(np.float32),
        box_mass=np.float32(BOX_MASS),
        num_frames=np.int64(num_frames),
        sim_hz=np.int64(SIM_HZ),
    )
    print(f"wrote {out}: {num_frames} frames (+{PAD} pad) at {SIM_HZ} Hz, box half extents {np.round(extents / 2, 3)}")


if __name__ == "__main__":
    main()
