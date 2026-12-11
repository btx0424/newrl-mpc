"""Planning scenarios: the task to build, what the planner traces, and how long a run lasts."""

from dataclasses import dataclass
from typing import Any, Literal

from newrl.tasks.drive import SpotArmChairDrag, SpotArmDrive, SpotArmPush
from newrl.tasks.upright import SpotArmConeUpright, SpotArmTireUpright


@dataclass(frozen=True)
class Scenario:
    """One planning problem.

    ``kind`` picks how a run is scored: ``drive`` reaches a base target,
    ``move`` takes a passive object to a goal, and ``upright`` stands a
    toppled object up with the gripper's help.
    """

    name: str
    kind: Literal["drive", "move", "upright"]
    task: Any
    """Task class, constructed with ``history``, ``episode_steps`` and ``cameras``."""
    steps: int
    horizon_steps: int
    arm: bool = True
    """Whether the planner also commands the arm."""
    obj: str | None = None
    """Passive object the planner traces and the run scores; ``None`` for driving."""


def register(store, project):
    store.store(f"{project}:Drive", Scenario(
        name="drive", kind="drive", task=SpotArmDrive, steps=300, horizon_steps=50, arm=False,
    ), group="scenario")
    store.store(f"{project}:Push", Scenario(
        name="push", kind="move", task=SpotArmPush, steps=400, horizon_steps=100,
        obj="box",
    ), group="scenario")
    store.store(f"{project}:Chair", Scenario(
        name="chair", kind="move", task=SpotArmChairDrag, steps=400, horizon_steps=100,
        obj="chair",
    ), group="scenario")
    store.store(f"{project}:Cone", Scenario(
        name="cone", kind="upright", task=SpotArmConeUpright, steps=750, horizon_steps=100,
        obj="object",
    ), group="scenario")
    store.store(f"{project}:Tire", Scenario(
        name="tire", kind="upright", task=SpotArmTireUpright, steps=750, horizon_steps=100,
        obj="object",
    ), group="scenario")
