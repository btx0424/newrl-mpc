"""G1 reference tracking: box carry (robokit `04_g1_carry`) and box climb (`03_g1_climb`)."""

from dataclasses import dataclass, field, replace
from functools import cache
from math import inf, sqrt
from pathlib import Path
from typing import Any, Self, TYPE_CHECKING, override

import newton
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.robots import ActuatorGroup, RobotConfig
from newrl.assets.robots.g1 import assetx_g1
from newrl.core.configs import EnvironmentConfig
from newrl.mdp.actions.joint import JointPosition
from newrl.mdp.observations import JointPosition as JointPositionObservation
from newrl.core.mdp import MDP, ObservationGroup, RewardGroup
from newrl.solver_adapters import MujocoSimConfig
from newrl.utils.config import runtime_field
from newrl.core.terrain import TerrainConfig
from newrl.utils.math import quat_conjugate, quat_mul, quat_rotate

if TYPE_CHECKING:
    from newrl.core.scene import Scene

DATA = Path(__file__).resolve().parents[2] / "data"
REFERENCE = DATA / "g1_carry_reference.npz"
CLIMB_REFERENCE = DATA / "g1_climb_reference.npz"


def g1_robokit_gains() -> RobotConfig:
    """NewRL's G1 with robokit's carry-scene actuators: kp 500, critical damping, armature 1, no torque limit.

    robokit's `processed/amass/unitree_g1/.../scene.xml` uses these on every joint;
    they are far stiffer than mjlab's motor-derived gains (arms ~14 N m/rad).
    Damping approximates MuJoCo's `dampratio=1` as 2 sqrt(kp * armature).
    """
    stiffness, armature = 500.0, 1.0
    actuator = ActuatorGroup(joint_names=(".*",), stiffness=stiffness, damping=2.0 * sqrt(stiffness * armature), armature=armature)
    return replace(assetx_g1(), actuators=(actuator,))


@cache
def load_reference(path: str) -> dict[str, np.ndarray]:
    """Read a reference written by scripts/export_robokit_{carry,climb}.py."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Missing {path}. Export it with robokit: uv run --with socksio scripts/export_robokit_<task>.py"
        )
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


@dataclass(frozen=True, kw_only=True)
class CarryBox:
    """A free cuboid with a given mass, its body frame at the cuboid centre."""

    half_extents: tuple[float, float, float]
    mass: float = 1.0
    friction: float = 1.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def build(self) -> newton.ModelBuilder:
        x, y, z = self.half_extents
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.density = self.mass / (8.0 * x * y * z)
        builder.default_shape_cfg.mu = self.friction
        body = builder.add_link(xform=wp.transform(self.position, wp.quat_identity()), label="base")
        root = builder.add_joint_free(body, label="root")
        builder.add_shape_box(body, hx=x, hy=y, hz=z)
        builder.add_articulation([root])
        return builder


@dataclass(frozen=True)
class BoxesTerrainConfig(TerrainConfig):
    """Ground plane plus static cuboids: centre poses (XYZ + XYZW) and half extents."""

    poses: tuple[tuple[float, ...], ...] = ()
    half_extents: tuple[tuple[float, float, float], ...] = ()

    @override
    def build(self, builder: newton.ModelBuilder) -> None:
        builder.add_ground_plane()
        for i, (pose, (x, y, z)) in enumerate(zip(self.poses, self.half_extents, strict=True)):
            xform = wp.transform(pose[:3], wp.quat(*pose[3:]))
            builder.add_shape_box(body=-1, xform=xform, hx=x, hy=y, hz=z, label=f"obstacle_{i}")


def rotation_error(quat: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Rotation vector of `reference^-1 * quat` (XYZW), on the short arc."""
    delta = quat_mul(quat_conjugate(reference), quat)
    delta = torch.where(delta[..., 3:] < 0, -delta, delta)
    vector, w = delta[..., :3], delta[..., 3:]
    norm = vector.norm(dim=-1, keepdim=True)
    scale = torch.where(norm < 1e-9, torch.full_like(norm, 2.0), 2.0 * torch.atan2(norm, w) / norm.clamp_min(1e-9))
    return vector * scale


@dataclass(frozen=True)
class StateTracking:
    """Negative weighted state-error norm, as robokit's `StateTask` (no velocity term).

    Compares the successor state with `mdp_state.target_*`, the reference frame
    the action was meant to reach. Root and box positions are world-frame errors;
    rotations are body-frame rotation vectors; joints are coordinate errors.
    """

    robot: str = "robot"
    box: str | None = "box"
    root_body: str = "pelvis"
    root_position: float = 3.0
    root_rotation: float = 1.0
    joint: float = 1.0
    box_position: float = 3.0
    box_rotation: float = 1.0
    _root_index: int = runtime_field(-1)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = {(self.robot, "body_pose_w"), (self.robot, "joint_pos")}
        return frozenset(fields | ({(self.box, "body_pose_w")} if self.box else set()))

    @property
    def range(self) -> tuple[float, float]:
        return -inf, 0.0

    def _initialize(self, scene: "Scene") -> Self:
        (index,), _ = scene.entities[self.robot].find_bodies(self.root_body)
        return replace(self, _root_index=index)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        root = physical_state[self.robot, "body_pose_w"][:, self._root_index]
        target_root = mdp_state["target_root_pose"]
        errors = [
            self.root_position * (root[:, :3] - target_root[:, :3]),
            self.root_rotation * rotation_error(root[:, 3:], target_root[:, 3:]),
            self.joint * (physical_state[self.robot, "joint_pos"] - mdp_state["target_joint_pos"]),
        ]
        if self.box:
            box, target_box = physical_state[self.box, "body_pose_w"][:, 0], mdp_state["target_box_pose"]
            errors.append(self.box_position * (box[:, :3] - target_box[:, :3]))
            errors.append(self.box_rotation * rotation_error(box[:, 3:], target_box[:, 3:]))
        return -torch.cat(errors, dim=-1).norm(dim=-1, keepdim=True)


@dataclass(frozen=True)
class SiteTracking:
    """Negative weighted squared world-position error of body-fixed sites, as robokit's `SensorTask`.

    Each site is a point at `offsets[i]` in body `bodies[i]`; it is compared with
    `mdp_state.target_site_pos` [*, S, 3]. Cost: sum_i weight * |error_i|^2.
    """

    bodies: tuple[str, ...]
    offsets: tuple[tuple[float, float, float], ...]
    robot: str = "robot"
    weight: float = 10.0
    _body_indices: torch.Tensor | None = runtime_field(None)
    _offsets: torch.Tensor | None = runtime_field(None)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.robot, "body_pose_w")})

    @property
    def range(self) -> tuple[float, float]:
        return -inf, 0.0

    def _initialize(self, scene: "Scene") -> Self:
        entity = scene.entities[self.robot]
        indices, _ = entity.find_bodies(self.bodies, preserve_order=True)
        device = entity.joint_q_indices.device
        return replace(
            self,
            _body_indices=torch.tensor(indices, device=device),
            _offsets=torch.tensor(self.offsets, dtype=torch.float32, device=device),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        poses = physical_state[self.robot, "body_pose_w"][:, self._body_indices]
        sites = poses[..., :3] + quat_rotate(poses[..., 3:], self._offsets.expand(len(poses), -1, -1))
        error = sites - mdp_state["target_site_pos"]
        return -self.weight * error.square().sum(dim=(-1, -2)).unsqueeze(-1)


@dataclass
class ReferenceTrackingMDP(MDP):
    """Follow a robot (+ optional box) reference frame by frame from `start_frame`.

    `motion_t` is the frame of the current state; `target_*` hold frame
    `motion_t + 1`, which the next action should reach. Frames past the end
    repeat the last (padded) frame.
    """

    reference_path: str = str(REFERENCE)
    robot: str = "robot"
    box: str | None = "box"
    start_frame: int = 0
    _reference: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False)

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        data = load_reference(self.reference_path)
        robot = scene.entities[self.robot]
        device = robot.joint_q_indices.device
        names = [str(name) for name in data["joint_names"]]
        joints = [label.rsplit("/", 1)[-1] for label in robot.joint_names]
        if sorted(joints) != sorted(names):
            raise ValueError(f"Reference joints {names} do not match robot joints {joints}")
        order = [names.index(name) for name in joints]
        bound._reference = {
            "root_pose": torch.as_tensor(data["root_pose"], device=device),
            "joint_pos": torch.as_tensor(data["joint_pos"][:, order], device=device),
        }
        if self.box:
            bound._reference["box_pose"] = torch.as_tensor(data["box_pose"], device=device)
        if "site_pos" in data:
            bound._reference["site_pos"] = torch.as_tensor(data["site_pos"], device=device)
        return bound

    @property
    def num_reference_frames(self) -> int:
        return len(self._reference["root_pose"])

    def reference_frames(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Reference rows at `frames` (clamped to the padded end)."""
        frames = frames.clamp(0, self.num_reference_frames - 1)
        return {name: values[frames] for name, values in self._reference.items()}

    def _refresh_targets(self, state: TensorDict) -> None:
        target = self.reference_frames(state["motion_t"].squeeze(-1) + 1)
        for name, value in target.items():
            state[f"target_{name}"] = value

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["motion_t"] = torch.full((num_envs, 1), self.start_frame, dtype=torch.long, device=device)
        self._refresh_targets(state)
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (*super().replay_fields, "motion_t")

    @override
    def restore_replay_state(self, state: TensorDict) -> TensorDict:
        restored = super().restore_replay_state(state)
        self._refresh_targets(restored)
        return restored

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        state["motion_t"][ids] = self.start_frame
        self._refresh_targets(state)
        motion_t = state["motion_t"][ids].squeeze(-1)
        frame = self.reference_frames(motion_t)
        zeros = torch.zeros(len(motion_t), 6, device=motion_t.device)
        poses[self.robot] = TensorDict(
            {"root_pose": frame["root_pose"], "root_twist": zeros, "joint_pos": frame["joint_pos"]},
            batch_size=[len(motion_t)],
        )
        if self.box:
            poses[self.box] = TensorDict(
                {"root_pose": frame["box_pose"], "root_twist": zeros.clone()}, batch_size=[len(motion_t)]
            )
        return state, poses

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        state["motion_t"] = (state["motion_t"] + 1).clamp_max(self.num_reference_frames - 1)
        self._refresh_targets(state)
        return {}


def G1Carry(reference_path: str = str(REFERENCE), **overrides: Any) -> EnvironmentConfig:
    """G1 carrying a 1 kg box along the exported robokit reference, at 50 Hz control.

    Actions are absolute joint-position offsets from the nominal pose
    (`JointPosition(scale=1)`). No perturbations or randomization: the planner
    model and the executed system are the same.
    """
    data = load_reference(reference_path)
    mdp = ReferenceTrackingMDP(
        reference_path=reference_path,
        actions={"position": JointPosition(scale=1.0)},
        observations={"proprio": ObservationGroup({"joint_pos": JointPositionObservation("robot")})},
        rewards={"tracking": RewardGroup({"state": StateTracking()})},
    )
    box = CarryBox(
        half_extents=tuple(float(x) for x in data["box_half_extents"]),
        mass=float(data["box_mass"]),
        position=tuple(float(x) for x in data["box_pose"][0, :3]),
    )
    options: dict[str, Any] = dict(
        name="G1Carry",
        num_envs=1,
        sim_dt=0.005,
        substeps=4,
        solver=MujocoSimConfig(nconmax=120, njmax=500),
        robots={"robot": assetx_g1},
        objects={"box": box},
        mdp=mdp,
    )
    options.update(overrides)
    return EnvironmentConfig(**options)


def G1Climb(reference_path: str = str(CLIMB_REFERENCE), **overrides: Any) -> EnvironmentConfig:
    """G1 climbing a 0.7 m box on hands and knees from a low step, at 50 Hz control.

    Tracks the pelvis and joints (`StateTracking`, no box) plus the world positions
    of the feet and palms (`SiteTracking`, weight 10), as robokit's climb example.
    The boxes are static cuboids fitted to the clip's meshes.
    """
    data = load_reference(reference_path)
    sites = SiteTracking(
        bodies=tuple(str(b) for b in data["site_bodies"]),
        offsets=tuple(tuple(float(x) for x in o) for o in data["site_offsets"]),
    )
    mdp = ReferenceTrackingMDP(
        reference_path=reference_path,
        box=None,
        actions={"position": JointPosition(scale=1.0)},
        observations={"proprio": ObservationGroup({"joint_pos": JointPositionObservation("robot")})},
        rewards={"tracking": RewardGroup({"state": StateTracking(box=None), "sites": sites})},
    )
    terrain = BoxesTerrainConfig(
        poses=tuple(tuple(float(x) for x in p) for p in data["obstacle_pose"]),
        half_extents=tuple(tuple(float(x) for x in h) for h in data["obstacle_half_extents"]),
    )
    options: dict[str, Any] = dict(
        name="G1Climb",
        num_envs=1,
        sim_dt=0.005,
        substeps=4,
        solver=MujocoSimConfig(nconmax=120, njmax=500),
        robots={"robot": assetx_g1},
        terrain=terrain,
        mdp=mdp,
    )
    options.update(overrides)
    return EnvironmentConfig(**options)
