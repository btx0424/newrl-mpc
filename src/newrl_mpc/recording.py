"""Record executed states and the planner's expected trajectories for `scripts/view.py`."""

from pathlib import Path

import numpy as np
from tensordict import TensorDict

from .planner import SamplingMPC


class TrajectoryRecorder:
    """Executed `joint_q` per control step and, per plan, the planned world body poses.

    Saved to `<output>.trajectory.npz`:
      task, reference      the task name and reference file, to rebuild the scene
      joint_q              [steps + 1, nq] executed model coordinates of world 0
      plan_steps           [plans] control step at which each plan was made
      planned/<entity>     [plans, horizon, bodies, 7] expected body poses after each step
    """

    def __init__(self, task: str, reference: str) -> None:
        self.task, self.reference = task, reference
        self.joint_q: list[np.ndarray] = []
        self.plan_steps: list[int] = []
        self.planned: dict[str, list[np.ndarray]] = {}

    def step(self, sim: TensorDict) -> None:
        self.joint_q.append(sim["joint_q"][0].cpu().numpy())

    def plan(self, step: int, mpc: SamplingMPC) -> None:
        self.plan_steps.append(step)
        for entity, poses in mpc.planned.items():
            self.planned.setdefault(entity, []).append(poses[0].cpu().numpy())

    def save(self, output: str | Path) -> Path:
        path = Path(output).with_suffix(".trajectory.npz")
        planned = {f"planned/{entity}": np.stack(values) for entity, values in self.planned.items()}
        np.savez(
            path, task=self.task, reference=self.reference, joint_q=np.stack(self.joint_q),
            plan_steps=np.array(self.plan_steps, dtype=np.int64), **planned,
        )
        return path


def record_entities(env_config) -> tuple[str, ...]:
    """Robots and objects whose planned poses are worth drawing."""
    return (*env_config.robots, *env_config.objects)
