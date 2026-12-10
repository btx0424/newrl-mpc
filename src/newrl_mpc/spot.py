"""Spot with arm command channels, in the ranges SpotArmLoco trained on."""

from newrl_mpc.command_planner import CommandChannel

SPOT_VELOCITY_BOUNDS = ((-1.0, 1.0), (-0.7, 0.7), (-1.0, 1.0))
"""Forward, lateral and yaw rate; the trained command ranges."""

SPOT_ARM_BOUNDS = (
    (-1.0, 1.0), (-1.9, -0.1), (1.0, 2.4), (-1.5708, 1.5708), (-1.6, 0.0),
    (-0.7854, 0.7854), (-1.54, 0.0),
)
"""sh0, sh1, el0, el1, wr0, wr1 and the gripper (f1x): the ranges SpotArmLoco
sampled arm targets from, so every planned pose is one the controller balanced
under."""


def spot_channels(
    *,
    velocity_rate_cost: float = 0.3,
    arm: bool = True,
    arm_std: float = 0.1,
    arm_rate_cost: float = 1.0,
) -> tuple[CommandChannel, ...]:
    velocity = CommandChannel(
        "velocity_command", SPOT_VELOCITY_BOUNDS, std=(0.3, 0.2, 0.4),
        rate_cost=velocity_rate_cost,
    )
    if not arm:
        return (velocity,)
    return velocity, CommandChannel(
        "arm_command", SPOT_ARM_BOUNDS, std=(arm_std,) * len(SPOT_ARM_BOUNDS),
        rate_cost=arm_rate_cost,
    )
