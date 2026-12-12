"""Grip a chair with Spot's arm and move it to a goal with a scripted state machine.

The trained SpotArmLoco controller walks and holds the arm. This script writes
only its commands: base velocity and arm joint targets. Arm targets come from
inverse kinematics on gripper poses. Every world runs its own state machine:

    SETTLE -> APPROACH -> PREGRASP -> REACH -> CLOSE -> DRAG -> LOWER -> RELEASE -> DONE
                 ^------------- RETRY (missed or lost grip) ---------|

Each world samples its grasp site (seat front, seat sides, backrest rail or
one of the four legs) and
its settings (stand-off, speeds, grip depth, lift) from ranges, and half the
worlds pinch a chair leg rather than a seat edge, so one run of N worlds both
searches the settings and produces varied trajectories.

Writes under ``--out``:

* ``results.json``: every world's settings and outcome, plus success rates by
  grasp edge and by setting tercile;
* ``run.mp4`` and ``strip.jpg`` with ``--viewer mp4``: all worlds side by side;
* ``trajectories.pt`` with ``--save-trajectories``: per-step action (the command
  vector, in ``MDP.command_fields`` order), phase,
  base, chair and gripper poses for every world.

    python scripts/chair_fsm.py CHECKPOINT [--num-envs 16] [--steps 1500] [--seed 0]
"""

import argparse
import math
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.core.env import StatefulEnvironment
from newrl.sensors import ContactSensorConfig
from newrl.tasks.drive import CHAIR, SpotArmChairDrag
from newrl.utils.math import quat_rotate, quat_rotate_inverse, quat_yaw
from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets
from newrl_mpc.arm import GRAVITY, ArmIK, ArmKinematics, Commands, planar, wrap
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.report import frame_strip, write_results

PHASES = ("settle", "approach", "pregrasp", "reach", "close", "drag", "lower", "release", "done", "fail")
SETTLE, APPROACH, PREGRASP, REACH, CLOSE, DRAG, LOWER, RELEASE, DONE, FAIL = range(len(PHASES))

GRASP_CENTER = (0.21, 0.0, 0.008)
"""Where a gripped part's centre goes, in the wrist (``arm_link_wr1``) frame,
between the jaws. From the gripper's collision shapes: the fixed jaw's top is
at z = -0.036 and the palm ends at x = 0.146, so a 4 cm part centred here
clears the jaw by 2.4 cm and, with ``grip_depth`` up to 5 cm, stops short of
the palm. The finger opened to 1.4 rad clears it too. The offset is along the
jaw axis, so it stays right however the gripper is rolled."""
POST_ROLL = 0.7071
"""Jaw axis of a leg grasp, as the share of vertical and of horizontal: the
jaws close on the post's diagonal, 45 degrees from the seat-edge grasp. The
arm rolls the gripper with its forearm, and only reaches a level jaw when
fully extended, so 45 degrees is what a leg grasp can hold throughout."""
GRIPPER_OPEN, GRIPPER_CLOSED = -1.4, 0.0
CLOSE_TIME = 1.0
"""Seconds to close the finger. Closing jaws push the plate out toward the
fingertips, so a fast close shoves the chair over."""
BACK_OFF_TIME = 1.0
"""Seconds a regrasp spends opening and stepping back before the arm stows,
so stowing does not drag the chair up with it."""
STOW = (0.0, -1.9, 1.8, 0.0, -1.2, 0.0)
"""Arm raised while walking: the gripper about 0.8 m above the base, clear of
the chair top. The trained arm ranges cannot fold the arm closer than about
0.55 m ahead of the base, so raising it is the way out of the chair's way."""
IK_SEED = (0.0, -0.9, 1.2, 0.0, -0.9, 0.0)
"""Arm reaching forward at mid height: where IK starts when picking a site."""
TRANSFER_SPEED = 0.4
"""Gripper speed, m/s, carrying it over the pre-grasp point and down to it."""
ARM_RATE = (1.5,) * 6 + (3.0,)
"""Arm and gripper command rate limits, rad/s. They also smooth every switch
between stowed and reaching poses."""
SETTLE_TIME = 0.5
"""Seconds the gripper must hold the pre-grasp point before reaching in."""
GOAL_TOLERANCE = 0.2
"""Chair-to-goal distance that counts as delivered, SUMO's chair tolerance."""
MAX_TILT = math.radians(30.0)
DRAG_RAMP = 1.5
"""Seconds the drag takes to reach full speed. Setting off at once snaps the
chair about the grip and tips it, most of all when the grip is a leg."""

# Per-world settings, sampled uniformly. Wide ranges are deliberate: the
# outcomes rank them, and the spread is what makes trajectories diverse.
SETTINGS = {
    "standoff": (1.00, 1.08),       # base to grasp point, horizontally, m
    "walk_speed": (0.4, 0.9),       # approach speed cap, m/s
    "drag_speed": (0.2, 0.5),       # chair speed toward the goal, m/s
    "grip_depth": (0.03, 0.05),     # how far inside the edge to pinch, m
    "pregrasp": (0.14, 0.18),       # pre-grasp distance back along the approach, m
    "reach_time": (0.6, 1.5),       # pre-grasp to grasp, s
    "lift": (0.0, 0.04),            # raise the grip while dragging, m
    "site_noise": (0.0, 0.6),       # randomness in picking the grasp edge, rad
    "leg_height": (0.32, 0.46),     # where up a leg to pinch it, m above the floor
}
POST_SHARE = 0.5
"""Share of worlds that pinch a leg rather than a seat edge or the rail. Both
work, and mixing them is what makes the collected grasps diverse."""


# ---------------------------------------------------------------------------
# Grasp sites on the chair


@dataclass(frozen=True)
class Site:
    name: str
    point: tuple[float, float, float]
    """Edge point, ``grip_depth`` = 0, in the chair frame."""
    inward: tuple[float, float, float]
    """Direction from the edge into the plate: the gripper's pointing axis."""
    normal: tuple[float, float, float]
    """Plate normal: the jaw axis."""
    heading: tuple[float, float]
    """Horizontal direction the base faces when gripping, in the chair frame."""
    post: bool = False
    """A leg rather than a plate: ``point`` sits on the floor and the world's
    ``leg_height`` raises it."""


def chair_sites(chair) -> tuple[Site, ...]:
    x, y, h, t = chair.depth / 2, chair.width / 2, chair.seat_height, chair.thickness / 2
    seat = h - t
    sites = [
        Site("seat_front", (x, 0.0, seat), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0)),
        Site("seat_left", (0.0, y, seat), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0)),
        Site("seat_right", (0.0, -y, seat), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0)),
        Site("rail_back", (-x - chair.rail_overhang, 0.0, h + chair.back_height - t),
             (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0)),
    ]
    # Each leg is a square post whose outer faces are flush with the seat edges,
    # reachable from the chair's X side and from its Y side.
    for sx, xs in ((1.0, "front"), (-1.0, "back")):
        for sy, ys in ((1.0, "left"), (-1.0, "right")):
            sites.append(Site(
                f"leg_{xs}_{ys}_x", (sx * x, sy * (y - t), 0.0), (-sx, 0.0, 0.0),
                (0.0, POST_ROLL, POST_ROLL), (-sx, 0.0), post=True,
            ))
            sites.append(Site(
                f"leg_{xs}_{ys}_y", (sx * (x - t), sy * y, 0.0), (0.0, -sy, 0.0),
                (POST_ROLL, 0.0, POST_ROLL), (0.0, -sy), post=True,
            ))
    return tuple(sites)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False,
                        help="make the simulator repeat bit for bit from run to run")
    parser.add_argument("--retries", type=int, default=2, help="regrasps allowed before failing")
    parser.add_argument("--viewer", choices=("none", "mp4"), default="mp4")
    parser.add_argument("--cameras", choices=("none", "rgb", "depth", "rgbd"), default="none",
                        help="mount head and wrist cameras and record their frames")
    parser.add_argument("--save-trajectories", action="store_true")
    parser.add_argument("--out", default="recordings/chair_fsm")
    args = parser.parse_args()
    outputs = {"none": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[args.cameras]
    out = Path(args.out) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    task = SpotArmChairDrag(history=4, episode_steps=args.steps + 1, cameras=outputs)
    task.mdp.seed = args.seed
    task.object_seed = args.seed
    task.num_envs = args.num_envs
    task.deterministic = args.deterministic
    task = replace(task, sensors={
        **task.sensors, "chair_touch": ContactSensorConfig("robot", ".*", counterpart="chair"),
    })
    task.output_physical_fields = (
        *task.output_physical_fields,
        ("robot", "body_pose_w"), ("robot", "joint_pos"), ("chair", "body_pose_w"),
        ("chair_touch", "loaded"),
    )
    env = StatefulEnvironment(task)
    frames = CameraRecorder(env, out, args.steps) if outputs else None
    controller = load_controller(args.checkpoint, env)
    device, n, dt = env.device, args.num_envs, env.control_dt
    robot = env.scene.entities["robot"]
    (base_body,), _ = robot.find_bodies("base_link")
    (wrist_body,), _ = robot.find_bodies("arm_link_wr1")
    (finger_body,), _ = robot.find_bodies("arm_link_fngr")
    chair_body = env.scene.entities["chair"].root_body_index(env.model)
    joint_names = [name.rsplit("/", 1)[-1] for name in robot.joint_names]
    arm_joints = [joint_names.index(name) for name in
                  ("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1")]
    finger_joint = joint_names.index("arm_f1x")
    link_names = [name.rsplit("/", 1)[-1] for name in robot.body_names]

    arm = ArmKinematics(env, GRASP_CENTER)
    ik = ArmIK(arm, n)
    commands = Commands(env, arm_rate=ARM_RATE)
    sites = chair_sites(CHAIR)
    site_point = torch.tensor([s.point for s in sites], device=device)
    site_inward = torch.tensor([s.inward for s in sites], device=device)
    site_normal = torch.tensor([s.normal for s in sites], device=device)
    site_heading = torch.tensor([s.heading for s in sites], device=device)
    site_post = torch.tensor([float(s.post) for s in sites], device=device)
    stow = torch.tensor(STOW, device=device)
    seed = torch.tensor(IK_SEED, device=device)

    generator = torch.Generator(device).manual_seed(args.seed)
    settings = {
        name: low + (high - low) * torch.rand(n, device=device, generator=generator)
        for name, (low, high) in SETTINGS.items()
    }

    prefer_post = torch.rand(n, device=device, generator=generator) < POST_SHARE

    phase = torch.full((n,), SETTLE, device=device)
    phase_steps = torch.zeros(n, dtype=torch.long, device=device)
    settled_steps = torch.zeros(n, dtype=torch.long, device=device)
    site = torch.zeros(n, dtype=torch.long, device=device)
    retries = torch.zeros(n, dtype=torch.long, device=device)
    q_arm = stow.expand(n, 6).clone()
    finger = torch.full((n,), GRIPPER_OPEN, device=device)
    transfer = torch.zeros(n, 2, device=device)
    hold_q = q_arm.clone()
    hold_yaw = torch.zeros(n, device=device)
    pregrasp_start = torch.zeros(n, 3, device=device)
    pregrasp_from = torch.zeros(n, 3, device=device)
    fail_reason = ["" for _ in range(n)]
    grasped_at = torch.full((n,), float("nan"), device=device)
    delivered_at = torch.full((n,), float("nan"), device=device)
    max_tilt = torch.zeros(n, device=device)
    max_error = torch.zeros(n, device=device)
    site_log: list[list[str]] = [[] for _ in range(n)]
    touch_steps = torch.zeros(n, len(link_names), device=device)
    trajectory, actions = [], []

    def chair_frame(state):
        pose = state["chair", "body_pose_w"][:, chair_body]
        return pose[:, :3], pose[:, 3:7]

    def world_site(state, index, depth, lift=None):
        """Grip point, pointing axis, jaw axis and base heading of each world's site, in the world."""
        position, quat = chair_frame(state)
        inward = quat_rotate(quat, site_inward[index])
        up = site_post[index] * settings["leg_height"]
        local = site_point[index] + torch.stack((torch.zeros_like(up),) * 2 + (up,), -1)
        point = position + quat_rotate(quat, local) + depth[:, None] * inward
        if lift is not None:
            point = point + torch.stack((torch.zeros_like(lift),) * 2 + (lift,), -1)
        heading = quat_rotate(quat, torch.cat((site_heading[index], torch.zeros_like(depth[:, None])), -1))
        return point, inward, quat_rotate(quat, site_normal[index]), torch.atan2(heading[:, 1], heading[:, 0])

    def standoff_pose(point, heading, standoff):
        direction = torch.stack((heading.cos(), heading.sin()), -1)
        return point[:, :2] - standoff[:, None] * direction, heading

    def to_base(base, vector, *, position=True):
        offset = vector - base[:, :3] if position else vector
        return quat_rotate_inverse(base[:, 3:7], offset)

    def select_sites(state, mask):
        """Pick each masked world's grasp edge: the one facing the robot whose grip IK can reach."""
        if not bool(mask.any()):
            return
        ids = mask.nonzero().flatten()
        base = state["robot", "body_pose_w"][:, base_body]
        count = len(sites)
        scores = []
        for index in range(count):
            # The solver is sized for every world, so all are scored and the
            # picking worlds keep theirs.
            choice = torch.full((n,), index, device=device)
            point, inward, normal, heading = world_site(state, choice, settings["grip_depth"])
            xy, yaw = standoff_pose(point, heading, settings["standoff"])
            # Base frame at the stand-off, level, so the check does not depend on the current pose.
            frame = torch.cat((planar(torch.cat((xy, torch.zeros_like(xy[:, :1])), -1)),
                               torch.stack((torch.zeros_like(yaw),) * 2 + ((yaw / 2).sin(), (yaw / 2).cos()), -1)), -1)
            frame[:, 2] = base[:, 2]
            _, error = ik.solve(seed.expand(n, 6), to_base(frame, point),
                                to_base(frame, inward, position=False),
                                to_base(frame, normal, position=False))
            xy, heading, error, picking_base = xy[ids], heading[ids], error[ids], base[ids]
            to_standoff = xy - picking_base[:, :2]
            approach = torch.atan2(to_standoff[:, 1], to_standoff[:, 0])
            misalign = wrap(heading - approach).abs()
            misalign = torch.where(to_standoff.norm(dim=-1) < 0.3, torch.zeros_like(misalign), misalign)
            noise = settings["site_noise"][ids] * torch.randn(len(ids), device=device, generator=generator)
            wanted = prefer_post[ids] == bool(site_post[index])
            score = (misalign + noise
                     + torch.where(error > 0.03, torch.full_like(error, 1e3), torch.zeros_like(error))
                     + torch.where(wanted, torch.zeros_like(error), torch.full_like(error, 10.0)))
            scores.append(score)
        site[ids] = torch.stack(scores, -1).argmin(-1)
        for world in ids.tolist():
            site_log[world].append(sites[int(site[world])].name)

    def enter(mask, new_phase):
        phase[mask] = new_phase
        phase_steps[mask] = 0

    output = env.reset()
    carry = learner_reset(controller, output)
    viewer = None
    if args.viewer == "mp4":
        viewer = Mp4ViewerConfig(path=str(out / "run.mp4")).build(env)
        viewer.set_model(env.model)
        viewer.set_world_offsets(viewer_world_offsets(env.config.terrain, n))

    def record(step: int) -> None:
        if viewer is not None:
            viewer.begin_frame(step * dt)
            viewer.log_state(env.state)
            viewer.end_frame()

    record(0)
    goal = env.mdp_state["goal_xy"].clone()
    start_distance = (goal - chair_frame(output["physical_state"])[0][:, :2]).norm(dim=-1)
    print(f"{n} worlds: chair {start_distance.mean():.2f} m from its goal on average")
    steps = 0
    try:
        for step in range(args.steps):
            state = output["physical_state"]
            if frames is not None:
                frames.record(output, step)
            base = state["robot", "body_pose_w"][:, base_body]
            wrist = state["robot", "body_pose_w"][:, wrist_body]
            joints = state["robot", "joint_pos"]
            yaw = quat_yaw(base[:, 3:7])
            chair_position, chair_quat = chair_frame(state)
            tilt = torch.acos((1 - 2 * (chair_quat[:, 0] ** 2 + chair_quat[:, 1] ** 2)).clamp(-1, 1))
            measured = wrist[:, :3] + quat_rotate(wrist[:, 3:7], arm.center.expand(n, 3))
            to_goal = goal - chair_position[:, :2]
            touching = state["chair_touch", "loaded"].float()
            active = phase < DONE
            max_tilt = torch.where(active, torch.maximum(max_tilt, tilt), max_tilt)
            touch_steps += touching

            # --- transitions -------------------------------------------------
            # A reset output has no ending flags; every step output has them.
            ended = active & (
                output["terminated"].reshape(-1) if "terminated" in output.keys() else False
            )
            for world in ended.nonzero().flatten().tolist():
                fail_reason[world] = "robot fell"
            enter(ended, FAIL)
            toppled = (tilt > MAX_TILT) & active & ~ended
            for world in toppled.nonzero().flatten().tolist():
                fail_reason[world] = f"chair toppled during {PHASES[int(phase[world])]}"
            enter(toppled, FAIL)

            settle = (phase == SETTLE) & (phase_steps * dt >= 0.5)
            select_sites(state, settle)
            enter(settle, APPROACH)

            point, inward, normal, heading = world_site(state, site, settings["grip_depth"])
            target_xy, target_yaw = standoff_pose(point, heading, settings["standoff"])
            base_error = target_xy - base[:, :2]
            yaw_error = wrap(target_yaw - yaw)
            arrived = (base_error.norm(dim=-1) < 0.06) & (yaw_error.abs() < 0.1)
            go = (phase == APPROACH) & arrived & ((retries == 0) | (phase_steps * dt >= BACK_OFF_TIME))
            enter(go, PREGRASP)
            pregrasp_from[go] = measured[go]
            # Pre-grasp legs: level over the pre-grasp point, then down to it.
            first_pre = point - settings["pregrasp"][:, None] * inward
            first_hover = torch.cat((first_pre[:, :2], measured[:, 2:3].maximum(first_pre[:, 2:3])), -1)
            legs = torch.stack(((first_hover - measured).norm(dim=-1), (first_pre - first_hover).norm(dim=-1)), -1)
            transfer[go] = (legs / TRANSFER_SPEED).clamp(min=0.3)[go]
            slow = (phase == APPROACH) & (phase_steps * dt > 12.0)
            for world in slow.nonzero().flatten().tolist():
                fail_reason[world] = "approach timed out"
            enter(slow, FAIL)

            pre_point = point - settings["pregrasp"][:, None] * inward
            pre_error = (measured - pre_point).norm(dim=-1)
            # Reach only once the gripper has held the pre-grasp point for a while,
            # so the sag offset has settled: an unsettled one sends the jaw onto the plate.
            on_point = (phase == PREGRASP) & (phase_steps * dt >= transfer.sum(-1)) & (pre_error < 0.015)
            settled_steps = torch.where(on_point, settled_steps + 1, torch.zeros_like(settled_steps))
            reach = settled_steps * dt >= SETTLE_TIME
            pregrasp_start[reach] = pre_point[reach]
            enter(reach, REACH)

            grip_error = (measured - point).norm(dim=-1)
            reached = (phase == REACH) & (phase_steps * dt >= settings["reach_time"]) & (grip_error < 0.025)
            enter(reached, CLOSE)

            finger_q = joints[:, finger_joint]
            finger_touch = touching[:, finger_body] > 0
            closed = (phase == CLOSE) & (phase_steps * dt >= CLOSE_TIME + 0.2)
            holding = closed & finger_touch & (finger_q < GRIPPER_CLOSED - 0.06)
            grasped_at = torch.where(holding & grasped_at.isnan(), (step * dt) * torch.ones_like(grasped_at), grasped_at)
            if bool(holding.any()):
                # Raise the commanded grip straight up by ``lift``, keeping its orientation.
                center, pointing, jaw = arm.grasp_pose(q_arm)
                lift = torch.stack((torch.zeros_like(settings["lift"]),) * 2 + (settings["lift"],), -1)
                q_hold, _ = ik.solve(q_arm, center + lift, pointing, jaw)
                hold_q[holding] = q_hold[holding]
                hold_yaw[holding] = yaw[holding]
            enter(holding, DRAG)

            missed = (closed & ~holding) | (((phase == PREGRASP) | (phase == REACH)) & (phase_steps * dt > 6.0))
            lost = (phase == DRAG) & (grip_error > 0.10 + settings["lift"])
            delivered = (phase == DRAG) & (to_goal.norm(dim=-1) < GOAL_TOLERANCE)
            delivered_at = torch.where(delivered & delivered_at.isnan(), (step * dt) * torch.ones_like(delivered_at), delivered_at)
            enter(delivered, LOWER)
            # Set the chair back on all four legs before letting go: a chair
            # released while tilted on its far legs keeps falling.
            settled = (phase == LOWER) & (((phase_steps * dt >= 0.5) & (tilt < math.radians(3.0)))
                                          | (phase_steps * dt >= 2.0))
            enter(settled, RELEASE)
            drag_slow = (phase == DRAG) & (phase_steps * dt > 45.0)
            for world in drag_slow.nonzero().flatten().tolist():
                fail_reason[world] = "drag timed out"
            enter(drag_slow, FAIL)

            retry = missed | lost
            retries += retry.long()
            exhausted = retry & (retries > args.retries)
            for world in exhausted.nonzero().flatten().tolist():
                fail_reason[world] = "lost the grip" if bool(lost[world]) else "missed the grasp"
            enter(exhausted, FAIL)
            again = retry & ~exhausted
            select_sites(state, again)
            enter(again, APPROACH)

            released = (phase == RELEASE) & (phase_steps * dt >= 1.5)
            enter(released, DONE)

            # --- commands --------------------------------------------------
            gravity = quat_rotate_inverse(base[:, 3:7], torch.tensor((0.0, 0.0, -GRAVITY), device=device).expand(n, 3))
            velocity = torch.zeros(n, 3, device=device)
            finger_target = torch.full((n,), GRIPPER_OPEN, device=device)
            arm_target = stow.expand(n, 6).clone()

            walking = (phase == APPROACH) | (phase == PREGRASP) | (phase == REACH) | (phase == CLOSE)
            local = quat_rotate_inverse(base[:, 3:7], planar(torch.cat((base_error, torch.zeros_like(base_error[:, :1])), -1)))[:, :2]
            speed = torch.where(phase == APPROACH, settings["walk_speed"], torch.full_like(yaw, 0.3))
            planar_cmd = 1.5 * local
            scale = (speed / planar_cmd.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.0)
            planar_cmd = planar_cmd * scale[:, None]
            velocity = torch.where(walking[:, None], torch.cat((planar_cmd, (1.5 * yaw_error)[:, None]), -1), velocity)

            # Arm: IK toward the pre-grasp point, then along the approach line to the grip.
            fraction = (phase_steps * dt / settings["reach_time"]).clamp(max=1.0)
            # Pre-grasp: level at the stowed height over the pre-grasp point, then down.
            elapsed = phase_steps * dt
            hover = torch.cat((pre_point[:, :2], pregrasp_from[:, 2:3].maximum(pre_point[:, 2:3])), -1)
            first = (elapsed / transfer[:, 0]).clamp(max=1.0)[:, None]
            second = ((elapsed - transfer[:, 0]) / transfer[:, 1]).clamp(0.0, 1.0)[:, None]
            pre_path = torch.where((elapsed < transfer[:, 0])[:, None],
                                   pregrasp_from + first * (hover - pregrasp_from),
                                   hover + second * (pre_point - hover))
            arm_goal = torch.where((phase == PREGRASP)[:, None], pre_path,
                                   torch.where((phase == REACH)[:, None],
                                               pregrasp_start + fraction[:, None] * (point - pregrasp_start), point))
            # Closing holds the joints reached: tracking the chair's edge while the
            # jaws pinch it would follow any tilt the pinch starts and amplify it.
            reaching = (phase == PREGRASP) | (phase == REACH)
            q_ik, ik_error = ik.solve(q_arm, to_base(base, arm_goal),
                                      to_base(base, inward, position=False),
                                      to_base(base, normal, position=False),
                                      offset=arm.gravity_offset(torch.cat((q_arm, joints[:, finger_joint, None]), -1), gravity))
            q_arm = torch.where(reaching[:, None], q_ik, q_arm)
            max_error = torch.where(reaching, torch.maximum(max_error, ik_error), max_error)
            arm_target = torch.where((reaching | (phase == CLOSE))[:, None], q_arm, arm_target)
            finger_target = torch.where(phase == CLOSE,
                                        GRIPPER_OPEN + (GRIPPER_CLOSED - GRIPPER_OPEN) * (phase_steps * dt / CLOSE_TIME).clamp(max=1.0),
                                        finger_target)

            # Drag: hold the grip fixed on the base and walk the chair toward its goal.
            dragging = phase == DRAG
            chair_velocity = to_goal * (settings["drag_speed"] / to_goal.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.5)[:, None]
            chair_velocity = torch.where((to_goal.norm(dim=-1) < 0.4)[:, None],
                                         chair_velocity * (to_goal.norm(dim=-1) / 0.4)[:, None], chair_velocity)
            chair_velocity = chair_velocity * (phase_steps * dt / DRAG_RAMP).clamp(max=1.0)[:, None]
            drag_local = quat_rotate_inverse(base[:, 3:7], planar(torch.cat((chair_velocity, torch.zeros_like(yaw[:, None])), -1)))[:, :2]
            drag_cmd = torch.cat((drag_local, (1.5 * wrap(hold_yaw - yaw))[:, None]), -1)
            velocity = torch.where(dragging[:, None], drag_cmd, velocity)
            arm_target = torch.where(dragging[:, None], hold_q, arm_target)
            finger_target = torch.where(dragging, torch.full_like(finger_target, GRIPPER_CLOSED), finger_target)

            # A regrasp first opens and steps back with the arm where it was.
            backing = (phase == APPROACH) & (retries > 0) & (phase_steps * dt < BACK_OFF_TIME)
            arm_target = torch.where(backing[:, None], q_arm, arm_target)
            velocity = torch.where(backing[:, None], torch.tensor((-0.3, 0.0, 0.0), device=device).expand(n, 3), velocity)

            # Lower and release: the arm returns to the unlifted grip pose, closed,
            # then opens there and stays while the base backs the open gripper off
            # the edge; stowing any earlier sweeps the jaws up through the plate.
            lowering = phase == LOWER
            releasing = phase == RELEASE
            arm_target = torch.where((lowering | releasing)[:, None], q_arm, arm_target)
            finger_target = torch.where(lowering, torch.full_like(finger_target, GRIPPER_CLOSED), finger_target)
            velocity = torch.where((releasing & (phase_steps * dt >= 0.5))[:, None],
                                   torch.tensor((-0.3, 0.0, 0.0), device=device).expand(n, 3), velocity)

            # Gravity feedforward: offset the joint targets so the drives hold the
            # arm where IK put it. It is part of the command, so it is in the action.
            joint_goal = torch.cat((arm_target, finger_target[:, None]), -1)
            arm_command = torch.cat((arm_target + arm.gravity_offset(joint_goal, gravity), finger_target[:, None]), -1)
            row = commands.apply(carry.clone(), velocity, arm_command)
            if args.save_trajectories:
                actions.append(commands.action(row))
            output = env.step_(controller.act(row, deterministic=True))["next"]
            carry = output.select(*carry.keys())
            phase_steps += 1
            steps = step + 1
            record(steps)
            if args.save_trajectories:
                trajectory.append(torch.cat((
                    phase[:, None].float(), base, chair_position, chair_quat, measured, arm_goal,
                ), -1))
            if not bool((phase < DONE).any()):
                break
    finally:
        if viewer is not None:
            viewer.close()
        if frames is not None:
            frames.close(steps)

    state = output["physical_state"]
    final_distance = (goal - chair_frame(state)[0][:, :2]).norm(dim=-1)
    success = (phase == DONE) & (final_distance < GOAL_TOLERANCE + 0.05)
    worlds = []
    for world in range(n):
        worlds.append({
            "world": world,
            "settings": {name: float(value[world]) for name, value in settings.items()},
            "sites": site_log[world],
            "grasps": "leg" if bool(prefer_post[world]) else "plate",
            "success": bool(success[world]),
            "phase": PHASES[int(phase[world])],
            "fail_reason": fail_reason[world] or None,
            "retries": int(retries[world]),
            "grasped_s": float(grasped_at[world]),
            "delivered_s": float(delivered_at[world]),
            "start_distance": float(start_distance[world]),
            "final_distance": float(final_distance[world]),
            "max_tilt_deg": math.degrees(float(max_tilt[world])),
            "max_ik_error": float(max_error[world]),
            "contact_share": {
                link_names[i]: float(touch_steps[world, i] / steps)
                for i in range(len(link_names)) if float(touch_steps[world, i]) > 0
            },
        })
    by_site = {}
    for row in worlds:
        if row["sites"]:
            by_site.setdefault(row["sites"][-1], []).append(row["success"])
    terciles = {}
    for name in SETTINGS:
        ordered = sorted(worlds, key=lambda row: row["settings"][name])
        third = max(1, len(ordered) // 3)
        groups = (ordered[:third], ordered[third:-third] or ordered[third:], ordered[-third:])
        terciles[name] = [
            {"range": [g[0]["settings"][name], g[-1]["settings"][name]],
             "success_rate": sum(r["success"] for r in g) / len(g)} for g in groups if g
        ]
    reasons = {}
    for row in worlds:
        if not row["success"]:
            key = row["fail_reason"] or f"unfinished ({row['phase']})"
            reasons[key] = reasons.get(key, 0) + 1
    results = {
        "task": task.name,
        "seed": args.seed,
        "checkpoint": Path(args.checkpoint).name,
        "num_envs": n,
        "steps": steps,
        "seconds": steps * dt,
        "summary": {
            "success_rate": float(success.float().mean()),
            "by_last_site": {k: {"worlds": len(v), "success_rate": sum(v) / len(v)} for k, v in sorted(by_site.items())},
            "failures": reasons,
            "settings_terciles": terciles,
        },
        "worlds": worlds,
    }
    write_results(out / "results.json", results)
    if args.save_trajectories and trajectory:
        torch.save({
            "columns": ["phase", *[f"base_{c}" for c in ("x", "y", "z", "qx", "qy", "qz", "qw")],
                        "chair_x", "chair_y", "chair_z", "chair_qx", "chair_qy", "chair_qz", "chair_qw",
                        "grip_x", "grip_y", "grip_z", "target_x", "target_y", "target_z"],
            "phases": PHASES,
            "data": torch.stack(trajectory, 1).cpu(),
            "action": torch.stack(actions, 1).cpu(),
            "action_fields": commands.fields,
            "goal": goal.cpu(),
            "settings": {k: v.cpu() for k, v in settings.items()},
            "success": success.cpu(),
        }, out / "trajectories.pt")
    if viewer is not None:
        frame_strip(out / "run.mp4", out / "strip.jpg")

    print(f"success {int(success.sum())}/{n} ({float(success.float().mean()):.0%}) in {steps * dt:.1f} s")
    for name, entry in results["summary"]["by_last_site"].items():
        print(f"  {name:13s} {entry['worlds']:3d} worlds  {entry['success_rate']:.0%}")
    for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  failed: {reason} x{count}")
    print(f"results: {out}/")


if __name__ == "__main__":
    main()
    # Skip interpreter teardown: collecting Warp's and Newton's module objects
    # takes seconds and does nothing; every output is already written.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
