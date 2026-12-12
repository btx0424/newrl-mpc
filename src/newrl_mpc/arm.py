"""Spot arm kinematics and the command interface of the SpotArmLoco controller.

Scripted policies on top of the frozen controller write its commands only:
base velocity, body posture and arm joint targets. Those commands are the
downstream task's action (``MDP.command_fields``), so whatever a script
computes, including gravity feedforward and rate limits, ends up in one
command vector a learned policy could output in its place.
"""

import math

import newton
import numpy as np
import torch
import warp as wp
from robokit.helpers.ik import IKContext, IKSolver, IKSolverConfig
from robokit.robo import Robot, RobotSpec
from robokit.terms.dense import ConfigurationTask, FrameVectorTask, PositionLimit, PositionTask
from robokit.utils.warp_utils import wp_vec7
from tensordict import TensorDict

from newrl.core.env import StatefulEnvironment
from newrl_mpc.spot import SPOT_ARM_BOUNDS, SPOT_VELOCITY_BOUNDS

ARM_JOINTS = ("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1", "arm_f1x")
GRAVITY = 9.81


def _quat_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrix of a quaternion ``(x, y, z, w)``."""
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), -1).reshape(*q.shape[:-1], 3, 3)


def _skew(axis: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.tolist()
    return torch.tensor(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), device=axis.device)


def _axis_angle(skew: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation ``[..., 3, 3]`` about the unit axis whose cross matrix is ``skew``."""
    s, c = angle.sin()[..., None, None], angle.cos()[..., None, None]
    return torch.eye(3, device=angle.device) + s * skew + (1 - c) * (skew @ skew)


class ArmKinematics:
    """Kinematics, gravity and inverse kinematics of the arm, in the base frame.

    The arm's links, from ``arm_sh0`` out to the finger, are read from the
    Newton model with their masses, so everything here uses exactly the
    simulated geometry. Joint vectors follow :data:`ARM_JOINTS`; the six
    revolute arm joints are limited to the ranges SpotArmLoco trained on.
    ``center`` is the grasp centre in the wrist frame: where a gripped part
    sits between the jaws.
    """

    def __init__(
        self, env: StatefulEnvironment, center: tuple[float, float, float],
        base: str = "base_link", wrist: str = "arm_link_wr1",
    ):
        model, robot = env.model, env.scene.entities["robot"]
        (base_local,), _ = robot.find_bodies(base)
        (wrist_local,), _ = robot.find_bodies(wrist)
        base_body = int(robot.body_indices[0, base_local])
        wrist_body = int(robot.body_indices[0, wrist_local])
        child = wp.to_torch(model.joint_child).tolist()
        parent = wp.to_torch(model.joint_parent).tolist()
        kinds = wp.to_torch(model.joint_type).tolist()
        labels = [label.rsplit("/", 1)[-1] for label in model.joint_label]
        bodies = [label.rsplit("/", 1)[-1] for label in model.body_label]
        x_p, x_c = wp.to_torch(model.joint_X_p).cpu(), wp.to_torch(model.joint_X_c).cpu()
        axes = wp.to_torch(model.joint_axis).cpu()
        dof = wp.to_torch(model.joint_qd_start).tolist()
        masses = wp.to_torch(model.body_mass).cpu()
        coms = wp.to_torch(model.body_com).cpu()
        stiffness = wp.to_torch(model.joint_target_ke).cpu()
        device = env.device

        # Links in parent-before-child order: (parent link or -1 for the base,
        # joint transforms, rotation axis cross matrix or None, joint index in
        # ARM_JOINTS, mass, centre of mass, rotation axis or None, body name).
        self.links = []
        slot, frontier, gains = {base_body: -1}, [base_body], {}
        while frontier:
            body = frontier.pop(0)
            for joint, (p, c) in enumerate(zip(parent, child)):
                if p != body or (body == base_body and labels[joint] != ARM_JOINTS[0]):
                    continue
                revolute = kinds[joint] == int(newton.JointType.REVOLUTE)
                if not revolute and kinds[joint] != int(newton.JointType.FIXED):
                    raise ValueError("The arm may contain only revolute and fixed joints")
                index = ARM_JOINTS.index(labels[joint]) if revolute else None
                if revolute:
                    gains[index] = float(stiffness[dof[joint]])
                slot[c] = len(self.links)
                self.links.append((
                    slot[body],
                    x_p[joint, :3].to(device), _quat_matrix(x_p[joint, 3:7]).to(device),
                    x_c[joint, :3].to(device), _quat_matrix(x_c[joint, 3:7]).to(device),
                    _skew(axes[dof[joint]].to(device)) if revolute else None, index,
                    float(masses[c]), coms[c].to(device),
                    axes[dof[joint]].to(device) if revolute else None, bodies[c],
                ))
                frontier.append(c)
        if sorted(gains) != list(range(len(ARM_JOINTS))):
            raise ValueError(f"Expected the arm joints {ARM_JOINTS} below {base}")
        # Each arm joint only feels the links beyond it: mass per link for the
        # weighted centre-of-mass sum gravity needs, and the total behind it.
        beyond = torch.zeros(6, len(self.links), device=device)
        above: list[frozenset[int]] = []
        for position, link in enumerate(self.links):
            parent, index, mass = link[0], link[6], link[7]
            carried = (above[parent] if parent >= 0 else frozenset())
            above.append(carried if index is None else carried | {index})
            for joint in above[-1]:
                if joint < 6:
                    beyond[joint, position] = mass
        self._beyond = beyond
        self._beyond_mass = beyond.sum(-1)
        self.wrist = slot[wrist_body]
        self.stiffness = torch.tensor([gains[i] for i in range(6)], device=device)
        bounds = torch.tensor(SPOT_ARM_BOUNDS[:6], device=device)
        self.lower, self.upper = bounds[:, 0], bounds[:, 1]
        self.center = torch.tensor(center, device=device)

    def _frames(self, q: torch.Tensor) -> tuple[
        list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor
    ]:
        """Every link's pose, and each arm joint's axis and a point on it.

        All in the base frame. The axis and the joint's own origin are what
        both the Jacobian and the gravity torque are built from: a revolute
        joint carries a point at ``axis x (point - origin)``.
        """
        if q.shape[-1] == 6:
            q = torch.cat((q, torch.zeros_like(q[..., :1])), -1)
        frames: list[tuple[torch.Tensor, torch.Tensor]] = []
        axes: list[torch.Tensor | None] = [None] * 6
        origins: list[torch.Tensor | None] = [None] * 6
        base = (torch.zeros(*q.shape[:-1], 3, device=q.device),
                torch.eye(3, device=q.device).expand(*q.shape[:-1], 3, 3))
        for parent, t_p, r_p, t_c, r_c, skew, index, _, _, axis, _ in self.links:
            position, rotation = frames[parent] if parent >= 0 else base
            position = position + (rotation @ t_p[:, None])[..., 0]
            rotation = rotation @ r_p
            if skew is not None:
                if index < 6:
                    axes[index] = (rotation @ axis[:, None])[..., 0]
                    origins[index] = position
                rotation = rotation @ _axis_angle(skew, q[..., index])
            # Child frame: undo the child-side joint transform.
            rotation = rotation @ r_c.T
            position = position - (rotation @ t_c[:, None])[..., 0]
            frames.append((position, rotation))
        return frames, torch.stack(axes, -2), torch.stack(origins, -2)

    def links_forward(self, q: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Position ``[..., 3]`` and rotation ``[..., 3, 3]`` of every link."""
        return self._frames(q)[0]

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Wrist position and rotation for 6 (or 7) joint angles."""
        if q.shape[-1] == 6:
            q = torch.cat((q, torch.zeros_like(q[..., :1])), -1)
        return self.links_forward(q)[self.wrist]

    def grasp_pose(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Grasp centre, pointing axis (wrist X) and jaw axis (wrist Z), in the base frame."""
        position, rotation = self.forward(q)
        center = position + (rotation @ self.center[:, None])[..., 0]
        return center, rotation[..., :, 0], rotation[..., :, 2]

    def _potential(self, q: torch.Tensor, gravity: torch.Tensor) -> torch.Tensor:
        energy = q.new_zeros(())
        for (position, rotation), link in zip(self.links_forward(q), self.links):
            mass, com = link[7], link[8]
            energy = energy - mass * (gravity * (position + rotation @ com)).sum()
        return energy

    def gravity_offset(self, q: torch.Tensor, gravity: torch.Tensor) -> torch.Tensor:
        """Joint target offsets ``[n, 6]`` that hold the six arm joints at ``q`` against gravity.

        ``q`` holds the 7 arm joint angles and ``gravity`` the gravity vector
        in the base frame. A joint drive with stiffness ``k`` settles where
        ``k * (target - q)`` balances the generalized gravity force ``dV/dq``,
        so the offset is ``dV/dq / k``. The torque goes through the joints,
        so the base still carries the arm's weight.

        Closed form, from the same chain walk the Jacobian uses: a joint only
        feels the links beyond it, gravity pulls each at its centre of mass,
        and the generalized force is that load's moment about the joint's own
        axis. :meth:`_potential` is the energy this differentiates, kept as
        the statement of the model the tests check this against.
        """
        frames, axes, origins = self._frames(q)
        centers = torch.stack([position + (rotation @ link[8][:, None])[..., 0]
                               for (position, rotation), link in zip(frames, self.links)], -2)
        moment = (torch.einsum("jl,...lc->...jc", self._beyond, centers)
                  - self._beyond_mass[:, None] * origins)
        gravity = gravity[..., None, :].expand_as(moment)
        torque = -(axes * torch.cross(moment, gravity, dim=-1)).sum(-1)
        return torque / self.stiffness

    def urdf(self) -> str:
        """The chain from the base to the wrist as URDF, with the grasp frames robokit solves for.

        Newton places a child body at ``X_p * R(q) * X_c^-1`` from its parent,
        URDF at ``origin * R(q)``: the two agree once each URDF link frame is
        its Newton body frame times that body's ``X_c``, so a joint's origin
        is the parent's ``X_c^-1 * X_p``. Three fixed frames hang off the
        wrist: ``grasp`` at the grasp centre with the wrist's own axes, and
        ``grasp_x`` and ``grasp_z`` a metre along its pointing and jaw axes,
        so the vector from ``grasp`` to either is that axis.
        """
        chain, link = [], self.wrist
        while link >= 0:
            chain.append(link)
            link = self.links[link][0]
        chain.reverse()
        names = {-1: "base"}
        links, joints = ['<link name="base"/>'], []
        for position in chain:
            parent, t_p, r_p, _, _, _, index, _, _, axis, name = self.links[position]
            names[position] = name
            t_c, r_c = _child_side(self.links, parent)
            origin = _origin(r_c.T @ (t_p - t_c), r_c.T @ r_p)
            links.append(f'<link name="{name}"/>')
            if index is None:
                joints.append(f'<joint name="{name}_fixed" type="fixed"><parent link="{names[parent]}"/>'
                              f'<child link="{name}"/>{origin}</joint>')
                continue
            low, high = SPOT_ARM_BOUNDS[index]
            x, y, z = axis.tolist()
            joints.append(f'<joint name="{ARM_JOINTS[index]}" type="revolute"><parent link="{names[parent]}"/>'
                          f'<child link="{name}"/>{origin}<axis xyz="{x!r} {y!r} {z!r}"/>'
                          f'<limit lower="{low!r}" upper="{high!r}" effort="0" velocity="0"/></joint>')
        t_c, r_c = _child_side(self.links, self.wrist)
        frames = (("grasp", names[self.wrist], _origin(r_c.T @ (self.center - t_c), r_c.T)),
                  ("grasp_x", "grasp", '<origin xyz="1 0 0"/>'),
                  ("grasp_z", "grasp", '<origin xyz="0 0 1"/>'))
        for name, parent, origin in frames:
            links.append(f'<link name="{name}"/>')
            joints.append(f'<joint name="{name}_fixed" type="fixed"><parent link="{parent}"/>'
                          f'<child link="{name}"/>{origin}</joint>')
        return f'<robot name="spot_arm">{"".join(links)}{"".join(joints)}</robot>'


def _child_side(links: list, position: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The child-side joint transform of a link; the base has none."""
    if position < 0:
        return torch.zeros(3, device=links[0][1].device), torch.eye(3, device=links[0][1].device)
    return links[position][3], links[position][4]


def _origin(translation: torch.Tensor, rotation: torch.Tensor) -> str:
    """A URDF ``<origin>``: URDF's ``rpy`` composes as ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    r = rotation.double().cpu()
    if abs(float(r[2, 0])) < 1.0 - 1e-9:
        roll, pitch, yaw = (math.atan2(r[2, 1], r[2, 2]), math.asin(-r[2, 0]),
                            math.atan2(r[1, 0], r[0, 0]))
    else:  # pitch at +-90 degrees: only yaw - roll (or yaw + roll) is defined
        roll, pitch, yaw = 0.0, math.copysign(math.pi / 2, -r[2, 0]), math.atan2(-r[0, 1], r[1, 1])
    x, y, z = translation.double().tolist()
    return f'<origin xyz="{x!r} {y!r} {z!r}" rpy="{roll!r} {pitch!r} {yaw!r}"/>'


class ArmIK:
    """Inverse kinematics of the arm for a fixed number of worlds, solved by robokit.

    The grasp centre goes to a target in the base frame, the jaw axis (wrist
    Z) matches a plate normal, and the pointing axis (wrist X) leans toward a
    direction, each weighed against the position per world, so one solve
    serves worlds that want different trades: aiming the gripper at
    something wants the opposite balance to placing it. A rest term pulls
    toward the starting joints, because the elbow and wrist roll joints can
    trade rotation freely and without it consecutive solutions swap between
    them. The trained joint ranges are soft limits.

    robokit seeds a population of candidates around the starting joints,
    runs Levenberg-Marquardt with an adaptive trust region on all of them
    and keeps the best, in Warp kernels replayed from a CUDA graph. It runs
    on its own stream, ordered against PyTorch's at entry and exit.
    """

    SCALE = 20.0
    """Weight of the position rows. robokit's damping schedule is tuned for
    its presets' position weight, so the relative weights scale by this."""

    def __init__(self, arm: ArmKinematics, num_envs: int, *, rest_weight: float = 0.02):
        self.arm, self.num_envs = arm, num_envs
        self.device = arm.center.device
        device = wp.get_device(str(self.device))
        robot = Robot(RobotSpec.parse(arm.urdf()))
        if robot.spec.actuated_joint_names != list(ARM_JOINTS[:6]):
            raise ValueError(f"robokit ordered the arm joints {robot.spec.actuated_joint_names}")
        names = robot.spec.link_names
        grasp = names.index("grasp")
        self._axis_targets = torch.zeros(num_envs, 2, 3, device=self.device)
        self._axes = FrameVectorTask(robot, [grasp, grasp], [names.index("grasp_x"), names.index("grasp_z")],
                                     targets=wp.from_torch(self._axis_targets),
                                     weight=np.ones((num_envs, 2), dtype=np.float32))
        self._axes.init_buffers(device)
        config = (IKSolverConfig()
                  .add(PositionTask(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET,
                                    weight=self.SCALE))
                  .add(self._axes)
                  .add(ConfigurationTask(rest_q=IKContext.REST_Q, weight=self.SCALE * rest_weight))
                  .add(PositionLimit(weight=50.0)))
        self._solver = IKSolver(config, robot, "grasp", device=device)
        self._target = torch.zeros(num_envs, 1, 7, device=self.device)
        self._target[..., 3] = 1.0  # identity rotation, (w, x, y, z); only the position is matched
        self._target_wp = wp.from_torch(self._target, dtype=wp_vec7)
        self._axis_weights = wp.to_torch(self._axes.weights_wp)
        self._start = torch.zeros(num_envs, 6, device=self.device)
        self._start_state = robot.state(q=wp.from_torch(self._start))
        self._stream = wp.Stream(device)
        with wp.ScopedStream(self._stream):
            self._solver.warmup(num_envs)

    def solve(
        self, q: torch.Tensor, target: torch.Tensor, point: torch.Tensor, jaw: torch.Tensor,
        *, weights: tuple[float, float] | torch.Tensor = (0.1, 0.3),
        offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint angles ``[n, 6]`` placing the grasp centre at ``target``, and its error in m.

        ``q`` is where each world's arm starts and rests; ``weights`` are the
        pointing and jaw weights relative to the position, one pair or a
        per-world ``[n, 2]`` tensor. With a command ``offset`` such as
        :meth:`ArmKinematics.gravity_offset`, the result is clamped so that
        ``q + offset``, the command actually sent, stays in the trained
        ranges, which robokit holds only as soft limits.
        """
        w = (weights if isinstance(weights, torch.Tensor)
             else torch.tensor(weights, device=self.device).expand(self.num_envs, 2))
        self._start.copy_(q)
        self._target[:, 0, :3] = target
        self._axis_targets[:, 0] = point
        self._axis_targets[:, 1] = jaw
        self._axis_weights.copy_(self.SCALE * w)
        torch_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        self._stream.wait_stream(torch_stream)
        with wp.ScopedStream(self._stream):
            state = self._solver.solve(self._target_wp, init_state=self._start_state,
                                       rest_state=self._start_state)
        torch_stream.wait_stream(self._stream)
        solved = wp.to_torch(state.q).clone()
        lower, upper = self.arm.lower, self.arm.upper
        if offset is not None:
            lower, upper = lower - offset, upper - offset
        solved = torch.minimum(torch.maximum(solved, lower), upper)
        center, _, _ = self.arm.grasp_pose(solved)
        return solved, (center - target).norm(dim=-1)


class Commands:
    """Writes the controller's commands, which are the downstream task's action.

    ``apply`` sets every command field: base velocity, body posture (held at
    the task's default) and arm targets. Arm targets are rate limited against
    the command in force, which the observation's command group carries, so
    no state lives here and a reset needs no bookkeeping. The written
    commands are clamped to the trained ranges, and :meth:`action` returns
    them as one vector in ``MDP.command_fields`` order.
    """

    def __init__(self, env: StatefulEnvironment, *, arm_rate: tuple[float, ...] | None = None):
        offsets, column = {}, 0
        for name, term in env.mdp.observations["command"].terms:
            width = int(torch.Size(term.shape).numel())
            offsets[name] = slice(column, column + width)
            column += width
        self.fields = tuple(env.mdp.command_fields)
        if set(self.fields) != set(offsets):
            raise ValueError("The command observation must hold exactly the command fields")
        self.offsets = offsets
        if offsets["arm_command"].stop - offsets["arm_command"].start != len(SPOT_ARM_BOUNDS):
            raise ValueError("The arm command width does not match SPOT_ARM_BOUNDS")
        device = env.device
        v = torch.tensor(SPOT_VELOCITY_BOUNDS, device=device)
        a = torch.tensor(SPOT_ARM_BOUNDS, device=device)
        self.v_low, self.v_high = v[:, 0], v[:, 1]
        self.a_low, self.a_high = a[:, 0], a[:, 1]
        self.body = torch.tensor((env.mdp.height, env.mdp.pitch), device=device)
        self.arm_step = None if arm_rate is None else torch.tensor(arm_rate, device=device) * env.control_dt

    def apply(self, row: TensorDict, velocity: torch.Tensor, arm: torch.Tensor) -> TensorDict:
        observation = row["observation", "command"]
        velocity = velocity.clamp(self.v_low, self.v_high)
        arm = arm.clamp(self.a_low, self.a_high)
        if self.arm_step is not None:
            current = observation[:, self.offsets["arm_command"]]
            arm = current + (arm - current).clamp(-self.arm_step, self.arm_step)
        values = {
            "velocity_command": velocity,
            "body_command": self.body.expand(len(velocity), 2),
            "arm_command": arm,
        }
        for name, value in values.items():
            observation[:, self.offsets[name]] = value
        row["command"] = TensorDict(values, batch_size=row.batch_size)
        return row

    def action(self, row: TensorDict) -> torch.Tensor:
        """The written commands ``[n, 12]`` in ``MDP.command_fields`` order."""
        return torch.cat([row["command", name] for name in self.fields], -1)


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def planar(v: torch.Tensor) -> torch.Tensor:
    return torch.cat((v[..., :2], torch.zeros_like(v[..., :1])), -1)
