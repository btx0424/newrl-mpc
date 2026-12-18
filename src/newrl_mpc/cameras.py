"""Record camera images once per capture, not once per control step.

A camera slower than the control loop holds its frame between captures, so
storing every step would keep four identical copies of every frame at 10 Hz
under a 50 Hz controller. The sensors publish ``frame_index``, a per-world
count of captures, which says exactly when a frame is new.

What this writes is a frame table plus an index into it:

```text
cameras.json                     shapes, dtypes, mounts and capture rate
<camera>/rgb_0000.npy            uint8 [frames, H, W, 3], one row per capture
<camera>/depth_0000.npy          float16 [frames, H, W], meters, 0 invalid
<camera>/frame_world.npy         int32 [frames], the world each frame is from
<camera>/frame_step.npy          int32 [frames], the step it was captured on
<camera>/index.npy               int32 [worlds, steps], the frame each step
                                 sees, -1 before a world's first capture
```

The index is what makes a step cheap: every control step points at the frame
in force, and a step between captures costs four bytes rather than an image.
Reading one step back is ``frames[index[world, step]]``.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from newrl.core.configs import EnvironmentConfig
from newrl.core.env import StatefulEnvironment
from newrl.sensors import CameraConfig

_DTYPES = {"rgb": np.uint8, "depth": np.float16}


class CameraRecorder:
    """Stream camera frames to disk, one copy of each capture.

    Frames are appended in capture order across all worlds, so a world that
    captures on its own schedule, as it does after a partial reset, costs one
    row when it captures and nothing when it does not.
    """

    def __init__(
        self, env: StatefulEnvironment, out: Path, steps: int, *, chunk_frames: int = 512
    ) -> None:
        self.cameras = {
            name: sensor for name, sensor in env.config.sensors.items()
            if isinstance(sensor, CameraConfig) and name in env.scene.physical_read_plan
        }
        self.out, self.steps, self.chunk_frames = Path(out), steps, chunk_frames
        self.num_envs = env.num_envs
        self.control_dt = env.control_dt
        for name in self.cameras:
            (self.out / name).mkdir(parents=True, exist_ok=True)
        worlds = env.num_envs
        # Per camera: the last capture count seen, the frame each world is
        # holding, and the per-step pointers filled in as the run goes.
        self._seen = {name: torch.full((worlds,), -1, dtype=torch.int64, device=env.device)
                      for name in self.cameras}
        self._holding = {name: np.full(worlds, -1, dtype=np.int32) for name in self.cameras}
        self._index = {name: np.full((worlds, steps), -1, dtype=np.int32) for name in self.cameras}
        self._frames = {name: 0 for name in self.cameras}
        self._pending: dict[tuple[str, str], list[torch.Tensor]] = {}
        self._chunks = {name: 0 for name in self.cameras}
        self._frame_world: dict[str, list[np.ndarray]] = {name: [] for name in self.cameras}
        self._frame_step: dict[str, list[np.ndarray]] = {name: [] for name in self.cameras}

    def record(self, output: TensorDict, step: int) -> None:
        """Store any frame captured during ``step`` and point that step at it.

        ``output`` is a step or reset output carrying the camera fields. A
        world whose capture count has not moved keeps pointing at the frame
        it already holds, which is what the camera itself is showing.
        """
        if step >= self.steps:
            raise ValueError(f"Step {step} is past the {self.steps} steps this recorder was sized for")
        state = output["physical_state"]
        for name, config in self.cameras.items():
            index = state[name, "frame_index"][:, 0]
            fresh = index != self._seen[name]
            if bool(fresh.any()):
                worlds = fresh.nonzero().flatten()
                for field in config.outputs:
                    self._pending.setdefault((name, field), []).append(
                        state[name, field][worlds].cpu()
                    )
                count = len(worlds)
                first = self._frames[name]
                self._frame_world[name].append(worlds.to(torch.int32).cpu().numpy())
                self._frame_step[name].append(np.full(count, step, dtype=np.int32))
                self._holding[name][worlds.cpu().numpy()] = np.arange(
                    first, first + count, dtype=np.int32
                )
                self._frames[name] = first + count
                self._seen[name] = index.clone()
                if sum(len(part) for part in self._pending[name, config.outputs[0]]) >= self.chunk_frames:
                    self._flush(name)
            self._index[name][:, step] = self._holding[name]

    def _flush(self, name: str) -> None:
        """Write one chunk per field, in capture order."""
        for field in self.cameras[name].outputs:
            parts = self._pending.pop((name, field), [])
            if not parts:
                continue
            stacked = torch.cat(parts).numpy().astype(_DTYPES[field], copy=False)
            np.save(self.out / name / f"{field}_{self._chunks[name]:04d}.npy", stacked)
        self._chunks[name] += 1

    def close(self, steps: int | None = None) -> dict:
        """Flush, write the index and the manifest, and return the manifest."""
        used = self.steps if steps is None else min(steps, self.steps)
        manifest = {
            "num_envs": self.num_envs, "steps": used, "control_dt": self.control_dt,
            "cameras": {},
        }
        for name, config in self.cameras.items():
            self._flush(name)
            folder = self.out / name
            np.save(folder / "index.npy", self._index[name][:, :used])
            np.save(folder / "frame_world.npy", np.concatenate(self._frame_world[name])
                    if self._frame_world[name] else np.zeros(0, dtype=np.int32))
            np.save(folder / "frame_step.npy", np.concatenate(self._frame_step[name])
                    if self._frame_step[name] else np.zeros(0, dtype=np.int32))
            manifest["cameras"][name] = {
                "frames": self._frames[name],
                "chunks": self._chunks[name],
                "outputs": list(config.outputs),
                "shape": [config.height, config.width],
                "body": config.body, "pos": list(config.pos), "rpy": list(config.rpy),
                "fov_y": config.fov_y, "max_depth": config.max_depth,
                "update_every": config.update_every,
            }
        (self.out / "cameras.json").write_text(json.dumps(manifest, indent=2))
        return manifest


def load_camera_frames(out: Path, camera: str, field: str) -> np.ndarray:
    """Read one camera's frame table back, in capture order."""
    folder = Path(out) / camera
    chunks = sorted(folder.glob(f"{field}_*.npy"))
    if not chunks:
        raise FileNotFoundError(f"No {field} frames under {folder}")
    return np.concatenate([np.load(chunk) for chunk in chunks])


def _is_camera(term: object, cameras: set[str]) -> bool:
    return getattr(term, "sensor", None) in cameras


def without_cameras(config: EnvironmentConfig) -> EnvironmentConfig:
    """The same environment with its cameras and their observations removed.

    A planner rolls out thousands of worlds per decision and looks only at
    physics, so rendering inside it would cost more than the plan. The
    executed environment keeps its cameras; the models a planner samples on
    drop the sensors, the image fields that would build them, and every
    observation term that reads them. A group left empty is dropped too.
    """
    cameras = {name for name, sensor in config.sensors.items() if isinstance(sensor, CameraConfig)}
    if not cameras:
        return config
    observations = {}
    for name, group in config.mdp.observations.items():
        terms = tuple(
            (term_name, term) for term_name, term in group.terms if not _is_camera(term, cameras)
        )
        if terms:
            observations[name] = replace(group, terms=terms)
    return replace(
        config,
        sensors={name: sensor for name, sensor in config.sensors.items() if name not in cameras},
        output_physical_fields=tuple(
            field for field in config.output_physical_fields if field[0] not in cameras
        ),
        mdp=replace(config.mdp, observations=observations),
    )


def _camera_only_groups(config: EnvironmentConfig) -> tuple[str, ...]:
    """Observation groups made entirely of camera terms: the ones `without_cameras` drops."""
    cameras = {name for name, sensor in config.sensors.items() if isinstance(sensor, CameraConfig)}
    return tuple(
        name for name, group in config.mdp.observations.items()
        if group.terms and all(_is_camera(term, cameras) for _, term in group.terms)
    )


def without_camera_data(config: EnvironmentConfig, data: TensorDict) -> TensorDict:
    """A checkpoint or step output with everything the cameras own removed.

    A planner branches into a camera-free model (see `without_cameras`), which
    neither holds the sensors' checkpoint rows nor publishes their images or
    the image observation groups. Dropping them keeps the branch restorable
    and keeps the planner from tiling megabytes of pixels across draws it
    never reads.
    """
    names = tuple(
        name for name, sensor in config.sensors.items() if isinstance(sensor, CameraConfig)
    )
    if not names:
        return data
    prefixes = tuple(f"{name}:" for name in names)
    drop: list[tuple[str, ...] | str] = [
        key for key in data.keys() if isinstance(key, str) and key.startswith(prefixes)
    ]
    if "physical_state" in data.keys():
        physical = data["physical_state"].keys()
        drop.extend(("physical_state", name) for name in names if name in physical)
    groups = _camera_only_groups(config)
    if "observation" in data.keys():
        observed = data["observation"].keys()
        drop.extend(("observation", group) for group in groups if group in observed)
    if "next" in data.keys() and "observation" in data["next"].keys():
        observed = data["next", "observation"].keys()
        drop.extend(("next", "observation", group) for group in groups if group in observed)
    return data.exclude(*drop) if drop else data
