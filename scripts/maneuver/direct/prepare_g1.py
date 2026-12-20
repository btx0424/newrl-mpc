"""Export the installed NewRL G1 and stationary task settings for AnyMotion."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from newrl.assets.cooking import robot_model_dir
from newrl.tasks.maneuver.configs import G1JumpTurn270


def prepare(source, out):
    cfg = G1JumpTurn270()
    robot = cfg.robots["robot"]()
    spec = json.loads((source / "assets/g1/robot.json").read_text())
    bundle = robot_model_dir() / "g1"
    xml = ET.parse(bundle / "model.xml")
    model = mujoco.MjModel.from_xml_path(str(bundle / "model.xml"))
    original = ET.parse(source / spec["mjcf"])
    # Keep collision geometry and explicit inertials. The optimizer needs no meshes.
    for parent in xml.iter():
        for child in list(parent):
            if child.tag in ("asset", "actuator", "sensor") or (
                child.tag == "geom" and "mesh" in child.attrib
            ):
                parent.remove(child)
            elif child.tag == "geom":
                child.attrib.pop("material", None)
    for side in ("left", "right"):
        wrist = xml.find(f".//body[@name='{side}_wrist_yaw_link']")
        wrist.append(original.find(f".//body[@name='{side}_hand_point_contact']"))
        foot = xml.find(f".//body[@name='{side}_ankle_roll_link']")
        for label, x in [("upper", 0.123), ("lower", -0.044)]:
            for edge, y in [("left", 0.018), ("right", -0.018)]:
                ET.SubElement(foot, "site", name=f"{side}_foot_{label}_{edge}", pos=f"{x} {y} -0.030")
    out.mkdir(parents=True, exist_ok=True)
    xml.write(out / "robot.xml")
    stripped = mujoco.MjModel.from_xml_path(str(out / "robot.xml"))
    for i in range(1, model.nbody):
        source_body = model.body(i)
        dest = stripped.body(source_body.name)
        for key in ("mass", "inertia", "ipos", "iquat", "pos", "quat"):
            np.testing.assert_allclose(getattr(dest, key), getattr(source_body, key))
    for name in spec["joints"]:
        for key in ("axis", "range"):
            np.testing.assert_allclose(getattr(stripped.joint(name), key), getattr(model.joint(name), key))
    if cfg.mdp.actions["position"].alpha != 1:
        raise ValueError("Filtered actions require a filter state in the optimizer")
    spec.update(
        mjcf=str((out / "robot.xml").resolve()),
        armature={},
        pd={},
        limit_overrides={},
        friction=next(iter(robot.contact_friction.values()))[0],
    )
    defaults, scales = [], []
    for name in spec["joints"]:
        group = next(g for g in robot.actuators if any(re.fullmatch(p, name) for p in g.joint_names))
        spec["armature"][name] = group.armature
        spec["pd"][name] = {"kp": group.stiffness, "kd": group.damping}
        spec["limit_overrides"][name] = {"effort": group.effort_limit, "velocity": group.velocity_limit}
        default = next(v for p, v in robot.joint_position.items() if re.fullmatch(p, name))
        defaults.append(default)
        scales.append(next(v for p, v in cfg.mdp.actions["position"].scale.items() if re.fullmatch(p, name)))
        offset = next(
            (v for p, v in cfg.mdp.uniform_joint_position.items() if re.fullmatch(p, name)), (0.0, 0.0)
        )
        spec["stances"]["stand"]["joints"][name] = default + float(np.mean(offset))
    spec["control"] = {
        "defaults": defaults,
        "scales": scales,
        "dt": cfg.sim_dt,
        "substeps": cfg.substeps,
        "horizon": cfg.mdp.goal.horizon,
        "height": robot.position[2],
        "mass": float(model.body_mass.sum()),
    }
    (out / "robot.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out)
