"""Static holding torques along the carry reference on mjlab's G1 (the model NewRL simulates).

  .venv/bin/python scripts/export_feedforward.py

Per frame, at zero velocity: the gravity torques (MuJoCo `qfrc_bias`) plus, while
the box is off the floor, half its weight hanging from each wrist-yaw link.
`torque` ignores ground contact, so only its arm and waist columns are meaningful.
`stance_torque` also lets 6D wrenches at the reference stance feet (ankle-roll
origins below FOOT_CONTACT_HEIGHT) carry the floating base, giving leg torques too.
Writes data/g1_carry_feedforward.npz:
  joint_names    [29]      hinge order of mjlab's g1.xml
  torque         [T, 29]   holding torque without ground contact (N m)
  stance_torque  [T, 29]   holding torque with stance-foot support (N m)
  stance_feet    [T]       feet in stance per frame
"""

import glob
import sys
from pathlib import Path

import mujoco
import numpy as np
from assetx.vendor import cache_dir

DATA = Path(__file__).resolve().parents[1] / "data"
MJLAB_G1 = str(cache_dir() / "vendor/mujocolab__mjlab__*/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml")
LIFT_THRESHOLD = 0.02  # m above the box's starting height
HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_CONTACT_HEIGHT = 0.06  # m; ankle-roll origin height below which a reference foot is in stance


def main() -> None:
    xml = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(MJLAB_G1))[-1]
    ref = np.load(DATA / "g1_carry_reference.npz")
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a free root joint first")
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [model.joint(j).name for j in hinges]
    ref_names = [str(n) for n in ref["joint_names"]]
    qpos_adr = np.array([model.jnt_qposadr[j] for j in hinges])
    dof_adr = np.array([model.jnt_dofadr[j] for j in hinges])
    to_ref = [ref_names.index(name) for name in names]
    hands = [model.body(name).id for name in HANDS]
    half_weight = 0.5 * float(ref["box_mass"]) * 9.81
    box_floor = ref["box_pose"][0, 2]
    jac = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    feet = [model.body(name).id for name in FEET]
    torque = np.zeros((len(ref["root_pose"]), len(hinges)))
    stance_torque = np.zeros_like(torque)
    stance_feet = np.zeros(len(torque), dtype=np.int64)
    for t, (root, joints, box) in enumerate(zip(ref["root_pose"], ref["joint_pos"], ref["box_pose"])):
        data.qpos[:] = model.qpos0
        data.qpos[:7] = [*root[:3], root[6], *root[3:6]]  # XYZW -> WXYZ
        data.qpos[qpos_adr] = joints[to_ref]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        tau = data.qfrc_bias.copy()
        if box[2] > box_floor + LIFT_THRESHOLD:
            for body in hands:  # the motors also hold the box's weight pulling down on each hand
                mujoco.mj_jacBody(model, data, jac, None, body)
                tau += jac.T @ np.array([0.0, 0.0, half_weight])
        torque[t] = tau[dof_adr]
        # Stance: wrenches at the feet touching the floor balance the floating base (min-norm least squares).
        stance = [body for body in feet if data.xpos[body, 2] < FOOT_CONTACT_HEIGHT]
        if not stance:
            stance = feet
        jacobian = []
        for body in stance:
            mujoco.mj_jacBody(model, data, jac, jac_rot, body)
            jacobian += [jac.copy(), jac_rot.copy()]
        jc = np.concatenate(jacobian)  # [6 * feet, nv]
        wrench = np.linalg.lstsq(jc[:, :6].T, tau[:6], rcond=None)[0]
        stance_torque[t] = (tau - jc.T @ wrench)[dof_adr]
        stance_feet[t] = len(stance)
    out = DATA / "g1_carry_feedforward.npz"
    np.savez(
        out, joint_names=np.array(names), torque=torque.astype(np.float32),
        stance_torque=stance_torque.astype(np.float32), stance_feet=stance_feet,
    )
    print(f"stance feet per frame: {np.bincount(stance_feet, minlength=3)} (0/1/2); "
          f"max |stance torque| {np.round(np.abs(stance_torque).max(0), 1)}")
    lifted = int((ref["box_pose"][:, 2] > box_floor + LIFT_THRESHOLD).sum())
    print(f"wrote {out}: {torque.shape[0]} frames, box lifted in {lifted}; "
          f"max |torque| per joint {np.round(np.abs(torque).max(0), 1)}")


if __name__ == "__main__":
    main()
