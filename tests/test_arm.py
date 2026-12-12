"""The arm's kinematics, gravity feedforward and inverse kinematics.

Everything the scripts command goes through one chain read from the Newton
model. These pin that chain to the simulator, the closed-form gravity torque
to the gradient of the potential it claims, and the chain robokit solves on,
exported as URDF, to the same chain; then they check robokit's solve lands.
"""

import unittest

import torch
import warp as wp
from robokit.robo import Robot, RobotSpec

from newrl.core.env import StatefulEnvironment
from newrl.tasks.drive import SpotArmDoor
from newrl.utils.math import quat_rotate
from newrl_mpc.arm import ArmIK, ArmKinematics

GRASP_CENTER = (0.17, 0.0, -0.016)


class ArmTest(unittest.TestCase):
    """Builds the door task once; every check reads the same bound arm."""

    @classmethod
    def setUpClass(cls) -> None:
        task = SpotArmDoor(history=4, episode_steps=64)
        task.num_envs = 8
        task.output_physical_fields = (("robot", "body_pose_w"), ("robot", "joint_pos"))
        cls.env = StatefulEnvironment(task)
        cls.output = cls.env.reset()
        cls.arm = ArmKinematics(cls.env, GRASP_CENTER)
        cls.n = task.num_envs

    def joint_angles(self, seed: int) -> torch.Tensor:
        """Random angles well inside the trained bounds, where the chain is regular."""
        arm = self.arm
        generator = torch.Generator(self.env.device).manual_seed(seed)
        span = arm.upper - arm.lower
        unit = torch.rand(self.n, 6, device=self.env.device, generator=generator)
        return arm.lower + 0.15 * span + 0.7 * span * unit

    def test_gravity_offset_matches_autodiff(self) -> None:
        """The closed-form gravity torque is the gradient of the potential."""
        arm = self.arm
        for seed in (0, 3):
            q = torch.cat((self.joint_angles(seed),
                           torch.zeros(self.n, 1, device=self.env.device)), -1)
            gravity = torch.tensor((0.0, 0.0, -9.81), device=self.env.device).expand(self.n, 3)
            # Tilted too: the base pitches and rolls under the gait.
            tilted = torch.nn.functional.normalize(
                gravity + torch.randn(self.n, 3, device=self.env.device), dim=-1) * 9.81
            for vector in (gravity, tilted):
                expected = torch.func.vmap(torch.func.grad(arm._potential))(q, vector)
                expected = expected[:, :6] / arm.stiffness
                actual = arm.gravity_offset(q, vector)
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(float((actual - expected).abs().max()), 1e-5)

    def test_forward_kinematics_matches_the_simulator(self) -> None:
        """The chain is the simulator's own: our grasp centre against the simulated wrist."""
        env, arm = self.env, self.arm
        robot = env.scene.entities["robot"]
        (wrist_local,), _ = robot.find_bodies("arm_link_wr1")
        (base_local,), _ = robot.find_bodies("base_link")
        state = self.output["physical_state"]
        names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
        q = state["robot", "joint_pos"][:, [
            names.index(f"arm_{j}") for j in ("sh0", "sh1", "el0", "el1", "wr0", "wr1")]]

        wrist = state["robot", "body_pose_w"][:, wrist_local]
        expected = wrist[:, :3] + quat_rotate(wrist[:, 3:7], arm.center.expand(self.n, 3))

        # Ours comes out in the base frame; the simulator reports world.
        base = state["robot", "body_pose_w"][:, base_local]
        center, _, _ = arm.grasp_pose(q)
        actual = base[:, :3] + quat_rotate(base[:, 3:7], center)
        self.assertLess(float((actual - expected).abs().max()), 1e-5)

    def test_urdf_is_the_same_chain(self) -> None:
        """robokit's forward kinematics of the exported URDF is ours, grasp frames included."""
        arm = self.arm
        robot = Robot(RobotSpec.parse(arm.urdf()))
        names = robot.spec.link_names
        for seed in (0, 1, 2):
            q = self.joint_angles(seed)
            state = robot.forward_kinematics(robot.state(q=wp.from_torch(q.contiguous())))
            poses = wp.to_torch(state.T_world_link)
            center, pointing, jaw = arm.grasp_pose(q)
            grasp = poses[:, names.index("grasp"), :3]
            self.assertLess(float((grasp - center).abs().max()), 1e-5)
            self.assertLess(float((poses[:, names.index("grasp_x"), :3] - grasp - pointing).abs().max()), 1e-5)
            self.assertLess(float((poses[:, names.index("grasp_z"), :3] - grasp - jaw).abs().max()), 1e-5)

    def test_solve_reaches_a_reachable_pose(self) -> None:
        """From the middle of the ranges, the solve lands on a pose taken from the arm itself.

        Without the rest term, which otherwise holds the result a little
        short of a target this far from the start.
        """
        arm = self.arm
        ik = ArmIK(arm, self.n, rest_weight=0.0)
        goal = self.joint_angles(11)
        target, point, jaw = arm.grasp_pose(goal)
        start = (arm.lower + 0.5 * (arm.upper - arm.lower)).expand(self.n, 6)
        q, error = ik.solve(start, target, point, jaw, weights=(0.3, 0.3))
        self.assertLess(float(error.max()), 1e-4)
        _, pointing, jaws = arm.grasp_pose(q)
        self.assertGreater(float((pointing * point).sum(-1).min()), 0.99)
        self.assertGreater(float((jaws * jaw).sum(-1).min()), 0.99)

    def test_weights_are_per_world(self) -> None:
        """One solve trades pointing against position differently in each world.

        The pointing target is unreachable from the position target, so the
        position gives way only where the pointing weight is high.
        """
        arm = self.arm
        ik = ArmIK(arm, self.n)
        goal = self.joint_angles(5)
        target, point, jaw = arm.grasp_pose(goal)
        # Turn the pointing target well away from the pose that reaches it.
        tilted = torch.nn.functional.normalize(point + 1.5 * jaw.cross(point, dim=-1), dim=-1)
        heavy = torch.arange(self.n, device=self.env.device) % 2 == 0
        weights = torch.where(heavy[:, None], torch.tensor((3.0, 0.3), device=self.env.device),
                              torch.tensor((0.01, 0.3), device=self.env.device))
        q, error = ik.solve(goal, target, tilted, jaw, weights=weights)
        _, pointing, _ = arm.grasp_pose(q)
        aligned = (pointing * tilted).sum(-1)
        self.assertGreater(float(aligned[heavy].min()), float(aligned[~heavy].max()))
        self.assertGreater(float(error[heavy].min()), float(error[~heavy].max()))

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.env


if __name__ == "__main__":
    unittest.main()
