"""The camera recorder stores one copy of each frame and indexes every step.

A camera slower than the control loop repeats itself, so the recorder's job
is to keep each captured image once and leave every other step a pointer.
These check both halves: that what it stored is what the camera showed, and
that the pointers resolve back to it.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from newrl.core.env import StatefulEnvironment
from newrl.tasks.drive import SpotArmDoor
from newrl_mpc.cameras import CameraRecorder, load_camera_frames, without_camera_data, without_cameras

STEPS = 24
WORLDS = 3


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CameraRecorderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        task = SpotArmDoor(history=4, episode_steps=STEPS + 1, cameras=("rgb", "depth"))
        task.num_envs = WORLDS
        cls.env = StatefulEnvironment(task)
        cls.interval = task.sensors["head"].update_every
        cls.directory = tempfile.TemporaryDirectory()
        out = Path(cls.directory.name)
        recorder = CameraRecorder(cls.env, out, STEPS, chunk_frames=8)
        output = cls.env.reset()
        action = torch.zeros(WORLDS, cls.env.action_dim, device=cls.env.device)
        cls.seen = []
        for step in range(STEPS):
            row = output.select("observation", "mdp_state").clone()
            row["action"] = action
            output = cls.env.step_(row)["next"]
            recorder.record(output, step)
            cls.seen.append({
                name: output["physical_state", name, "rgb"].cpu().clone()
                for name in ("head", "wrist")
            })
        cls.manifest = recorder.close(STEPS)
        cls.out = out

    def test_every_step_resolves_to_the_image_the_camera_showed(self) -> None:
        """The frame a step points at is the image that step actually saw."""
        for name in ("head", "wrist"):
            frames = load_camera_frames(self.out, name, "rgb")
            index = np.load(self.out / name / "index.npy")
            self.assertEqual(index.shape, (WORLDS, STEPS))
            for step in range(STEPS):
                for world in range(WORLDS):
                    stored = torch.from_numpy(frames[index[world, step]])
                    torch.testing.assert_close(
                        stored, self.seen[step][name][world], atol=0, rtol=0,
                        msg=f"{name} world {world} step {step} resolved to the wrong frame",
                    )

    def test_each_capture_is_stored_once(self) -> None:
        """Steps between captures cost a pointer, not an image."""
        for name in ("head", "wrist"):
            stored = self.manifest["cameras"][name]["frames"]
            expected = WORLDS * (1 + (STEPS - 1) // self.interval)
            self.assertEqual(stored, expected)
            self.assertLess(stored, WORLDS * STEPS)
            # A frame belongs to the world that captured it, and was captured
            # no later than any step that points at it.
            world_of = np.load(self.out / name / "frame_world.npy")
            step_of = np.load(self.out / name / "frame_step.npy")
            index = np.load(self.out / name / "index.npy")
            worlds = np.repeat(np.arange(WORLDS)[:, None], STEPS, 1)
            self.assertTrue((world_of[index] == worlds).all())
            self.assertTrue((step_of[index] <= np.arange(STEPS)[None]).all())

    def test_depth_rides_along_with_colour(self) -> None:
        """One trace fills both tables, so they have the same rows."""
        for name in ("head", "wrist"):
            rgb = load_camera_frames(self.out, name, "rgb")
            depth = load_camera_frames(self.out, name, "depth")
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(depth.dtype, np.float16)
            self.assertEqual(rgb.shape[0], depth.shape[0])
            self.assertEqual(rgb.shape[1:3], depth.shape[1:])
            self.assertTrue((depth >= 0).all(), "depth stores zero for invalid pixels")

    def test_manifest_describes_the_mounts(self) -> None:
        manifest = json.loads((self.out / "cameras.json").read_text())
        self.assertEqual(manifest["num_envs"], WORLDS)
        self.assertEqual(manifest["steps"], STEPS)
        self.assertEqual(set(manifest["cameras"]), {"head", "wrist"})
        self.assertEqual(manifest["cameras"]["wrist"]["body"], "arm_link_wr1")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.directory.cleanup()
        del cls.env


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CameraObservationTest(unittest.TestCase):
    """Image groups are observed by the task and removed from planner models."""

    def test_observation_groups_follow_the_outputs(self) -> None:
        rgbd = SpotArmDoor(history=4, episode_steps=10, cameras=("rgb", "depth"))
        self.assertTrue({"extero_rgb", "extero_depth"} <= set(rgbd.mdp.observations))
        blind = SpotArmDoor(history=4, episode_steps=10)
        self.assertFalse({"extero_rgb", "extero_depth"} & set(blind.mdp.observations))

    def test_the_planner_model_drops_image_observations(self) -> None:
        task = SpotArmDoor(history=4, episode_steps=10, cameras=("rgb", "depth"))
        task.num_envs = 2
        planner_model = without_cameras(task)
        self.assertNotIn("extero_rgb", planner_model.mdp.observations)
        self.assertNotIn("extero_depth", planner_model.mdp.observations)
        self.assertIn("task", planner_model.mdp.observations)
        self.assertFalse({"head", "wrist"} & set(planner_model.sensors))
        env = StatefulEnvironment(planner_model)
        output = env.reset()
        self.assertNotIn("extero_rgb", output["observation"].keys())

    def test_without_camera_data_drops_the_image_groups(self) -> None:
        task = SpotArmDoor(history=4, episode_steps=10, cameras=("rgb", "depth"))
        task.num_envs = 2
        env = StatefulEnvironment(task)
        output = env.reset()
        self.assertIn("extero_rgb", output["observation"].keys())
        stripped = without_camera_data(task, output)
        self.assertNotIn("extero_rgb", stripped["observation"].keys())
        self.assertNotIn("extero_depth", stripped["observation"].keys())
        self.assertIn("proprio", stripped["observation"].keys())
