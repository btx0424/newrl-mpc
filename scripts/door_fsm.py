"""Open a latched door with Spot's arm and walk through it, with a scripted state machine.

The trained SpotArmLoco controller walks and holds the arm. This script writes
only its commands: base velocity and arm joint targets from inverse kinematics.
Every world runs its own state machine:

    SETTLE -> APPROACH -> PREGRASP -> REACH -> CLOSE -> TURN -> OPEN -> RELEASE -> THROUGH -> DONE
                 ^------------ RETRY (missed the lever or the latch held) ---|

The gripper pinches the lever bar, turns it down along its arc until the latch
lets go, and the base carries the lever round the hinge to swing the door off
the latch. Then the gripper lets go and the robot walks through the doorway.

The panel swings one way only, so the side a world spawns on decides the job:
short of the door the robot pushes it away and sweeps through behind it, beyond
the door it pulls the panel toward itself and must open it far enough to walk
through the gap beside it. :data:`newrl.tasks.drive.DOOR_SPAWNS` puts half the
worlds on each side, off to a side of the doorway and facing away from it, so
every world starts with a turn.

While it has no grip, the gripper looks at the lever: it is held where stowing
puts it but aimed at the grip point, so a wrist camera added later sees the
target on the way in.

Each world samples its settings (stand-off, grip point on the lever, turn
angle, speeds) from ranges, so one run of N worlds both searches the settings
and produces varied trajectories. Writes under ``--out``:

* ``results.json``: every world's settings and outcome, plus success rates by
  setting tercile;
* ``run.mp4`` and ``strip.jpg`` with ``--viewer mp4``;
* ``trajectories.pt`` with ``--save-trajectories``: per-step action (the command
  vector, in ``MDP.command_fields`` order), phase, base pose, door joints, latch
  state and gripper position for every world.

    python scripts/door_fsm.py CHECKPOINT [--num-envs 16] [--steps 2000] [--seed 0]
"""

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

from newrl.algos.rollout import learner_reset
from newrl.control import load_controller
from newrl.core.env import StatefulEnvironment
from newrl.sensors import ContactSensorConfig
from newrl.tasks.drive import DOOR, SpotArmDoor
from newrl.utils.math import quat_from_yaw, quat_mul, quat_rotate, quat_rotate_inverse, quat_yaw
from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets
from newrl_mpc.arm import GRAVITY, ArmIK, ArmKinematics, Commands, planar, wrap
from newrl_mpc.cameras import CameraRecorder
from newrl_mpc.report import frame_strip, write_results

PHASES = ("settle", "approach", "pregrasp", "reach", "close", "turn", "open", "release",
          "through", "done", "fail")
(SETTLE, APPROACH, PREGRASP, REACH, CLOSE, TURN, OPEN, RELEASE,
 THROUGH, DONE, FAIL) = range(len(PHASES))

GRASP_CENTER = (0.17, 0.0, -0.016)
"""Where the lever bar's axis goes, in the wrist (``arm_link_wr1``) frame. The
palm ends at x = 0.146 and the jaws reach x = 0.24, so a 2.2 cm bar here sits
just off the palm while the jaw tips stop short of the panel 5.6 cm behind the
bar. The fixed jaw's top is at z = -0.036, 0.9 cm under the bar."""
GRIPPER_OPEN, GRIPPER_CLOSED = -1.4, 0.0
STOW = (0.0, -1.9, 1.8, 0.0, -1.2, 0.0)
"""Arm raised while walking up to the door. Also where the gripper is held
while it looks at the lever, which only changes the wrist's orientation."""
TRANSFER_SPEED = 0.4
"""Gripper speed, m/s, carrying it over the pre-grasp point and in to it."""
ARM_RATE = (1.5,) * 6 + (3.0,)
"""Arm and gripper command rate limits, rad/s. They also smooth every switch
between stowed, gripping and walking-through poses."""
LOOK_POSE_TARGET = (0.8, 0.0, 0.3)
"""Where the grasp centre is carried, in the base frame, while the gripper only
looks at the lever: out ahead at the lever's height. Stowed it is folded onto
``arm_sh1``'s limit, and from there the wrist has no room left to swivel and
aim; out here it does, and the reach in to the pre-grasp point is shorter."""
LOOK_WEIGHTS = (3.0, 0.3)
"""IK pointing and jaw weights while the gripper only looks at the lever. Aim far outranks the
carry position here, the reverse of a grasp: what a wrist camera needs is the
lever in frame, and the arm is carrying nothing it has to place. At this weight
the solver will give up tens of centimeters of position to aim squarely."""
SETTLE_TIME = 0.5
CLOSE_TIME = 0.6
BACK_OFF_TIME = 1.0
LATCH_RELEASE = 0.5
"""Lever angle at which the door's latch lets go (``door()``'s ``Latch``)."""
BAR_OFFSET = 0.076
"""Lever bar axis from the panel's mid-plane: half the panel, the stand-off and the bar radius."""
PUSH_LEAD, PULL_LEAD = 0.25, 0.4
"""Hinge angle the base aims past the door's own. The arm is frozen on the
lever, so the base's goal is wherever it would have to stand to hold the lever
that much further round the hinge; leaning ahead of the door is what opens it,
and the same lead pushes or pulls depending on which side the robot is on. A
push only has to clear the latch and leaning hard on it loses the lever, while
a pull drags the whole panel round a right angle, walking backwards."""
PUSH_OPEN_SPEED, PULL_OPEN_SPEED = (0.15, 0.30), (0.35, 0.60)
"""Base speed while swinging the door open, m/s, by side, for the same reason."""
PUSH_ANGLE = (0.15, 0.30)
"""Hinge angle at which a pushing robot lets the lever go. It only has to clear
the latch, because the robot then walks through behind the panel, sweeping it."""
PULL_ANGLE = (1.50, 1.70)
"""Hinge angle a pulling robot takes the door to before letting go. The panel
swings into the side it stands on, so it has to come most of the way round
before there is a gap to walk through. Past about 70 degrees the panel's hinge
edge presses into its own jamb and springs back, and this asks for more than
that on purpose: the robot leans the door into the jamb and lets go, and what
it springs back to is a wider opening than stopping short of the jam leaves."""
PULL_STANDOFF = 2.0
"""How far back a pulling robot crosses the room to the doorway, in m. The
panel sweeps 0.9 m of the side it stands on and Spot is 1.1 m long, so crossing
any closer catches the open door with its own body and shuts it again."""
THROUGH_POSE_TARGET = (0.85, 0.0, 0.35)
"""Gripper position, in the base frame, while walking through: straight ahead
at the panel's mid height. Held off to one side, it hooks on a jamb."""
CLEAR = 1.0
"""How far past the door plane the base must get to count as through."""

SETTINGS = {
    "standoff": (0.96, 1.05),       # base to lever bar, along the door normal, m
    "lateral": (-0.10, 0.10),       # base offset from the grip point along the door, m
    "along": (0.07, 0.11),          # grip point from the lever pivot, m
    "pregrasp": (0.10, 0.14),       # pre-grasp distance back from the bar, m
    "walk_speed": (0.4, 0.8),       # approach speed cap, m/s
    "reach_time": (0.9, 1.4),       # pre-grasp to grasp, s
    "turn_angle": (-1.2, -0.9),     # commanded lever angle, past the release to press against the spring, rad
    "turn_time": (0.8, 1.5),        # lever turn duration, s
    "open_speed_fraction": (0.0, 1.0),  # where in its side's speed range the base opens
    "open_fraction": (0.0, 1.0),    # where in its side's angle range the lever is let go
    "through_speed": (0.3, 0.6),    # forward speed through the doorway, m/s
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False,
                        help="make the simulator repeat bit for bit from run to run")
    parser.add_argument("--retries", type=int, default=2, help="regrasps allowed before failing")
    parser.add_argument("--viewer", choices=("none", "mp4"), default="mp4")
    parser.add_argument("--cameras", choices=("none", "rgb", "depth", "rgbd"), default="none",
                        help="mount head and wrist cameras and record their frames")
    parser.add_argument("--save-trajectories", action="store_true")
    parser.add_argument("--out", default="recordings/door_fsm")
    args = parser.parse_args()
    outputs = {"none": (), "rgb": ("rgb",), "depth": ("depth",), "rgbd": ("rgb", "depth")}[args.cameras]
    out = Path(args.out) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    task = SpotArmDoor(history=4, episode_steps=args.steps + 1, cameras=outputs)
    task.mdp.seed = args.seed
    task.num_envs = args.num_envs
    task.deterministic = args.deterministic
    task = replace(task, sensors={
        **task.sensors, "door_touch": ContactSensorConfig("robot", ".*", counterpart="door"),
    })
    task.output_physical_fields = (
        *task.output_physical_fields,
        ("robot", "body_pose_w"), ("robot", "joint_pos"), ("door", "body_pose_w"),
        ("door", "joint_pos"), ("door", "latch_locked"), ("door_touch", "loaded"),
    )
    env = StatefulEnvironment(task)
    frames = CameraRecorder(env, out, args.steps) if outputs else None
    controller = load_controller(args.checkpoint, env)
    device, n, dt = env.device, args.num_envs, env.control_dt
    robot, door = env.scene.entities["robot"], env.scene.entities["door"]
    (base_body,), _ = robot.find_bodies("base_link")
    (wrist_body,), _ = robot.find_bodies("arm_link_wr1")
    (finger_body,), _ = robot.find_bodies("arm_link_fngr")
    (frame_body,), _ = door.find_bodies("frame")
    (panel_body,), _ = door.find_bodies("panel")
    (handle_body,), _ = door.find_bodies("handle")
    (hinge_joint,), _ = door.find_joints("hinge")
    (lever_joint,), _ = door.find_joints("handle")
    finger_joint = [name.rsplit("/", 1)[-1] for name in robot.joint_names].index("arm_f1x")
    link_names = [name.rsplit("/", 1)[-1] for name in robot.body_names]

    arm = ArmKinematics(env, GRASP_CENTER)
    ik = ArmIK(arm, n)
    commands = Commands(env, arm_rate=ARM_RATE)
    stow = torch.tensor(STOW, device=device)
    ex, ey, ez = torch.eye(3, device=device).expand(n, 3, 3).unbind(1)
    # Arm held straight out ahead while walking through, solved once.
    through_pose, _ = ik.solve(stow.expand(n, 6),
                               torch.tensor(THROUGH_POSE_TARGET, device=device).expand(n, 3), ex, ez)
    look_point = torch.tensor(LOOK_POSE_TARGET, device=device).expand(n, 3)
    look_weights = torch.tensor(LOOK_WEIGHTS, device=device).expand(n, 2)
    grasp_weights = torch.tensor((0.1, 0.3), device=device).expand(n, 2)

    generator = torch.Generator(device).manual_seed(args.seed)
    output = env.reset()
    carry = learner_reset(controller, output)

    spawn = output["physical_state"]
    spawn_frame = spawn["door", "body_pose_w"][:, frame_body]
    spawn_base = spawn["robot", "body_pose_w"][:, base_body]
    # The panel swings toward the door frame's +Y, so a robot that spawns on
    # that side has to pull it open and travel the other way through. `side`
    # turns the frame's +Y into this world's direction of travel; every bearing
    # below is built from it, so one sign carries the difference.
    pulling = ((spawn_base[:, :3] - spawn_frame[:, :3])
               * quat_rotate(spawn_frame[:, 3:7], ey)).sum(-1) > 0
    side = torch.where(pulling, -1.0, 1.0)

    settings = {
        name: low + (high - low) * torch.rand(n, device=device, generator=generator)
        for name, (low, high) in SETTINGS.items()
    }
    def per_side(push_range, pull_range, fraction):
        """A setting whose useful range is not the same pushing as pulling."""
        low, high = (torch.where(pulling, torch.full_like(side, pull), torch.full_like(side, push))
                     for pull, push in zip(pull_range, push_range, strict=True))
        return low + (high - low) * fraction

    settings["open_angle"] = per_side(PUSH_ANGLE, PULL_ANGLE, settings["open_fraction"])
    settings["open_speed"] = per_side(PUSH_OPEN_SPEED, PULL_OPEN_SPEED, settings["open_speed_fraction"])
    open_lead = torch.where(pulling, PULL_LEAD, PUSH_LEAD)

    phase = torch.full((n,), SETTLE, device=device)
    phase_steps = torch.zeros(n, dtype=torch.long, device=device)
    settled_steps = torch.zeros(n, dtype=torch.long, device=device)
    retries = torch.zeros(n, dtype=torch.long, device=device)
    q_arm = stow.expand(n, 6).clone()
    transfer = torch.zeros(n, 2, device=device)
    pregrasp_from = torch.zeros(n, 3, device=device)
    pregrasp_start = torch.zeros(n, 3, device=device)
    hold_q = torch.zeros(n, 6, device=device)
    fail_reason = ["" for _ in range(n)]
    unlatched_at = torch.full((n,), float("nan"), device=device)
    opened_at = torch.full((n,), float("nan"), device=device)
    through_at = torch.full((n,), float("nan"), device=device)
    max_hinge = torch.zeros(n, device=device)
    committed = torch.zeros(n, dtype=torch.bool, device=device)
    touch_steps = torch.zeros(n, len(link_names), device=device)
    trajectory, actions = [], []

    def enter(mask, new_phase):
        phase[mask] = new_phase
        phase_steps[mask] = 0

    def to_base(base, vector, *, position=True):
        offset = vector - base[:, :3] if position else vector
        return quat_rotate_inverse(base[:, 3:7], offset)

    def unit(vector):
        return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def lever_grasp(state, angle):
        """Grip point and jaw axis on the robot's side of the lever bar, lever at ``angle``."""
        pivot = state["door", "body_pose_w"][:, handle_body, :3]
        panel = state["door", "body_pose_w"][:, panel_body, 3:7]
        half = angle / 2
        turn = torch.stack((torch.zeros_like(half), half.sin(), torch.zeros_like(half), half.cos()), -1)
        lever = quat_mul(panel, turn)
        local = torch.stack((-settings["along"], -side * BAR_OFFSET, torch.zeros_like(angle)), -1)
        return pivot + quat_rotate(lever, local), quat_rotate(lever, ez)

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
            frame = state["door", "body_pose_w"][:, frame_body]
            door_q = state["door", "joint_pos"]
            hinge, lever = door_q[:, hinge_joint], door_q[:, lever_joint]
            locked = state["door", "latch_locked"].reshape(-1)
            measured = wrist[:, :3] + quat_rotate(wrist[:, 3:7], arm.center.expand(n, 3))
            touching = state["door_touch", "loaded"].float()
            # This world's direction of travel through the doorway.
            through = side[:, None] * quat_rotate(frame[:, 3:7], ey)
            along_door = quat_rotate(frame[:, 3:7], ex)
            door_yaw = torch.atan2(through[:, 1], through[:, 0])
            depth = ((base[:, :3] - frame[:, :3]) * through).sum(-1)
            active = phase < DONE
            max_hinge = torch.where(active, torch.maximum(max_hinge, hinge), max_hinge)
            touch_steps += touching

            # --- transitions -------------------------------------------------
            ended = active & (
                output["terminated"].reshape(-1) if "terminated" in output.keys() else False
            )
            for world in ended.nonzero().flatten().tolist():
                fail_reason[world] = f"robot fell during {PHASES[int(phase[world])]}"
            enter(ended, FAIL)

            enter((phase == SETTLE) & (phase_steps * dt >= 0.5), APPROACH)

            point, jaw = lever_grasp(state, torch.zeros_like(hinge))
            target_xy = (point - settings["standoff"][:, None] * through
                         + settings["lateral"][:, None] * along_door)[:, :2]
            base_error = target_xy - base[:, :2]
            yaw_error = wrap(door_yaw - yaw)
            arrived = (base_error.norm(dim=-1) < 0.05) & (yaw_error.abs() < 0.08)
            go = (phase == APPROACH) & arrived & ((retries == 0) | (phase_steps * dt >= BACK_OFF_TIME))
            enter(go, PREGRASP)
            pregrasp_from[go] = measured[go]
            # Pre-grasp legs: level over the pre-grasp point, then in to it.
            first_pre = point - settings["pregrasp"][:, None] * through
            first_hover = torch.cat((first_pre[:, :2], measured[:, 2:3].maximum(first_pre[:, 2:3])), -1)
            legs = torch.stack(((first_hover - measured).norm(dim=-1), (first_pre - first_hover).norm(dim=-1)), -1)
            transfer[go] = (legs / TRANSFER_SPEED).clamp(min=0.3)[go]
            slow = (phase == APPROACH) & (phase_steps * dt > 20.0)
            for world in slow.nonzero().flatten().tolist():
                fail_reason[world] = "approach timed out"
            enter(slow, FAIL)

            pre_point = point - settings["pregrasp"][:, None] * through
            pre_error = (measured - pre_point).norm(dim=-1)
            on_point = (phase == PREGRASP) & (phase_steps * dt >= transfer.sum(-1)) & (pre_error < 0.02)
            settled_steps = torch.where(on_point, settled_steps + 1, torch.zeros_like(settled_steps))
            reach = settled_steps * dt >= SETTLE_TIME
            pregrasp_start[reach] = pre_point[reach]
            enter(reach, REACH)

            grip_error = (measured - point).norm(dim=-1)
            # 3 cm: the closing finger draws the bar down into the jaw from there.
            reached = (phase == REACH) & (phase_steps * dt >= settings["reach_time"]) & (grip_error < 0.03)
            enter(reached, CLOSE)

            finger_q = joints[:, finger_joint]
            closed = (phase == CLOSE) & (phase_steps * dt >= CLOSE_TIME + 0.2)
            # On the bar the finger stops short of shut and presses it.
            holding = closed & (touching[:, finger_body] > 0) & (finger_q < GRIPPER_CLOSED - 0.02)
            enter(holding, TURN)

            unlatched = (phase == TURN) & ~locked & (lever < -LATCH_RELEASE)
            unlatched_at = torch.where(unlatched & unlatched_at.isnan(), torch.full_like(unlatched_at, step * dt), unlatched_at)
            hold_q[unlatched] = q_arm[unlatched]
            enter(unlatched, OPEN)

            opened = (phase == OPEN) & (hinge >= settings["open_angle"])
            opened_at = torch.where(opened & opened_at.isnan(), torch.full_like(opened_at, step * dt), opened_at)
            enter(opened, RELEASE)

            missed = (closed & ~holding) | (
                ((phase == PREGRASP) | (phase == REACH)) & (phase_steps * dt > 8.0))
            # A pull swings the panel through a quarter turn, so it takes far
            # longer on the arc than a push that only clears the latch.
            open_timeout = torch.where(pulling, 30.0, 4.0)
            stuck = ((phase == TURN) & (phase_steps * dt > settings["turn_time"] + 3.0)) | (
                (phase == OPEN) & (phase_steps * dt > open_timeout))
            retry = missed | stuck
            retries += retry.long()
            exhausted = retry & (retries > args.retries)
            for world in exhausted.nonzero().flatten().tolist():
                fail_reason[world] = "latch held" if bool(stuck[world]) else "missed the lever"
            enter(exhausted, FAIL)
            enter(retry & ~exhausted, APPROACH)

            enter((phase == RELEASE) & (phase_steps * dt >= 1.0), THROUGH)
            passed = (phase == THROUGH) & (depth > CLEAR)
            through_at = torch.where(passed & through_at.isnan(), torch.full_like(through_at, step * dt), through_at)
            enter(passed, DONE)
            blocked = (phase == THROUGH) & (phase_steps * dt > 20.0)
            for world in blocked.nonzero().flatten().tolist():
                fail_reason[world] = "did not get through"
            enter(blocked, FAIL)

            # --- commands --------------------------------------------------
            gravity = quat_rotate_inverse(base[:, 3:7], torch.tensor((0.0, 0.0, -GRAVITY), device=device).expand(n, 3))
            offset = arm.gravity_offset(torch.cat((q_arm, joints[:, finger_joint, None]), -1), gravity)
            velocity = torch.zeros(n, 3, device=device)
            finger_target = torch.full((n,), GRIPPER_OPEN, device=device)
            arm_target = stow.expand(n, 6).clone()

            walking = (phase == APPROACH) | (phase == PREGRASP) | (phase == REACH) | (phase == CLOSE)
            local = quat_rotate_inverse(base[:, 3:7], planar(torch.cat((base_error, torch.zeros_like(yaw[:, None])), -1)))[:, :2]
            speed = torch.where(phase == APPROACH, settings["walk_speed"], torch.full_like(yaw, 0.3))
            planar_cmd = 1.5 * local
            planar_cmd = planar_cmd * (speed / planar_cmd.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.0)[:, None]
            velocity = torch.where(walking[:, None], torch.cat((planar_cmd, (1.5 * yaw_error)[:, None]), -1), velocity)

            # Look at the lever: hold the grasp centre out ahead and
            # aim the pointing axis at the grip point, keeping the jaws level so
            # the turn into the pre-grasp is small. A wrist camera here watches
            # the lever through the approach and through a regrasp.
            aim = unit(point - (base[:, :3] + quat_rotate(base[:, 3:7], look_point)))
            level = unit(ez - (ez * aim).sum(-1, keepdim=True) * aim)
            # Arm: over the pre-grasp point, in along the door normal, then the lever's arc.
            elapsed = phase_steps * dt
            hover = torch.cat((pre_point[:, :2], pregrasp_from[:, 2:3].maximum(pre_point[:, 2:3])), -1)
            first = (elapsed / transfer[:, 0]).clamp(max=1.0)[:, None]
            second = ((elapsed - transfer[:, 0]) / transfer[:, 1]).clamp(0.0, 1.0)[:, None]
            pre_path = torch.where((elapsed < transfer[:, 0])[:, None], pregrasp_from + first * (hover - pregrasp_from),
                                   hover + second * (pre_point - hover))
            fraction = (phase_steps * dt / settings["reach_time"]).clamp(max=1.0)
            turn = settings["turn_angle"] * (phase_steps * dt / settings["turn_time"]).clamp(max=1.0)
            arc_point, arc_jaw = lever_grasp(state, torch.where(phase == TURN, turn, torch.zeros_like(turn)))
            arm_goal = torch.where((phase == PREGRASP)[:, None], pre_path,
                                   torch.where((phase == REACH)[:, None],
                                               pregrasp_start + fraction[:, None] * (point - pregrasp_start),
                                               arc_point))
            jaw_goal = torch.where((phase == TURN)[:, None], arc_jaw, jaw)
            normal = to_base(base, through, position=False)
            reaching = (phase == PREGRASP) | (phase == REACH) | (phase == TURN)
            looking = (phase == SETTLE) | (phase == APPROACH)
            # One solve serves both: looking worlds aim the gripper from the
            # carry position, reaching worlds place it on the lever, and the
            # per-world weights carry the opposite trades the two want.
            solving = looking | reaching
            at_look = looking[:, None]
            if bool(solving.any()):
                q_solved, _ = ik.solve(
                    q_arm,
                    torch.where(at_look, look_point, to_base(base, arm_goal)),
                    torch.where(at_look, to_base(base, aim, position=False), normal),
                    torch.where(at_look, to_base(base, level, position=False),
                                to_base(base, jaw_goal, position=False)),
                    weights=torch.where(at_look, look_weights, grasp_weights), offset=offset)
                q_arm = torch.where(solving[:, None], q_solved, q_arm)
            arm_target = torch.where((looking | reaching | (phase == CLOSE))[:, None], q_arm, arm_target)
            gripping = (phase == CLOSE) | (phase == TURN) | (phase == OPEN)
            closing = GRIPPER_OPEN + (GRIPPER_CLOSED - GRIPPER_OPEN) * (phase_steps * dt / CLOSE_TIME).clamp(max=1.0)
            finger_target = torch.where(gripping, torch.where(phase == CLOSE, closing, GRIPPER_CLOSED), finger_target)

            # A regrasp opens the gripper and steps back the way it came.
            backing = (phase == APPROACH) & (retries > 0) & (phase_steps * dt < BACK_OFF_TIME)
            backward = quat_rotate_inverse(base[:, 3:7], -0.3 * through)[:, :2]
            velocity = torch.where(backing[:, None], torch.cat((backward, torch.zeros_like(yaw[:, None])), -1), velocity)

            # Open: the arm is frozen on the lever, so the base carries it round
            # the hinge. Aim for the stance that would hold the lever OPEN_LEAD
            # further open than the door is: that leans into the door on the
            # push side and backs along the swing arc on the pull side, so one
            # servo both pushes and pulls, and it needs no tangent of its own.
            held_point, _ = lever_grasp(state, lever)
            hinge_local = quat_rotate_inverse(frame[:, 3:7], held_point - frame[:, :3])
            radius_x, radius_y = hinge_local[:, 0] + DOOR.width / 2, hinge_local[:, 1]
            lead_c, lead_s = open_lead.cos(), open_lead.sin()
            swung = torch.stack((lead_c * radius_x - lead_s * radius_y - DOOR.width / 2,
                                 lead_s * radius_x + lead_c * radius_y, hinge_local[:, 2]), -1)
            grip_goal = frame[:, :3] + quat_rotate(frame[:, 3:7], swung)
            # The panel turns about the world's +Z, so the base's heading tracks
            # the hinge angle one for one and the grip stays square in the jaws.
            yaw_goal = door_yaw + hinge + open_lead
            hold_point, _, _ = arm.grasp_pose(hold_q)
            base_goal = grip_goal[:, :2] - quat_rotate(quat_from_yaw(yaw_goal), hold_point)[:, :2]
            open_local = quat_rotate_inverse(base[:, 3:7], planar(torch.cat(
                (base_goal - base[:, :2], torch.zeros_like(yaw[:, None])), -1)))[:, :2]
            open_cmd = 1.5 * open_local
            open_cmd = open_cmd * (settings["open_speed"] / open_cmd.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.0)[:, None]
            opening = phase == OPEN
            arm_target = torch.where(opening[:, None], hold_q, arm_target)
            velocity = torch.where(opening[:, None], torch.cat(
                (open_cmd, (1.5 * wrap(yaw_goal - yaw))[:, None]), -1), velocity)

            # Release: open on the lever, then bring the arm out ahead for the walk.
            releasing = phase == RELEASE
            arm_target = torch.where((releasing & (phase_steps * dt < 0.5))[:, None], hold_q, arm_target)
            walking_through = (releasing & (phase_steps * dt >= 0.5)) | (phase == THROUGH)
            # The arm leads the way on the push side, sweeping the panel ahead
            # of the robot. On the pull side the panel stands beside the path
            # instead, and an arm held out there catches it and shuts it again.
            arm_target = torch.where(walking_through[:, None],
                                     torch.where(pulling[:, None], stow.expand(n, 6), through_pose),
                                     arm_target)

            # Through: line up on the doorway's centre and walk the direction
            # of travel. A pushed panel has swung away ahead of the robot and a
            # pulled one is at a right angle, so either way the opening is
            # clear. What is not clear, on the pull side, is the room: the panel
            # swept the near half of it. So a pulling robot first backs out past
            # the panel's reach, then crosses to the centre line out there, and
            # only then walks in. Lining up and walking in at once carries its
            # own body through the open door and shuts it again.
            # A pulled panel stands in its own doorway, covering width * cos
            # of it from the hinge jamb, so the gap left to walk through is
            # centred half of that toward the latch jamb. Reading the hinge
            # live aims for the gap the door is actually leaving, which keeps
            # the robot off the panel edge even if the door settles back.
            gap_centre = torch.where(pulling, DOOR.width * hinge.cos() / 2, torch.zeros_like(hinge))
            centre_offset = ((base[:, :3] - frame[:, :3]) * along_door).sum(-1) - gap_centre
            lateral = quat_rotate_inverse(base[:, 3:7], -centre_offset[:, None] * along_door)[:, :2]
            forward = quat_rotate_inverse(base[:, 3:7], through)[:, :2]
            clear_back = depth <= -PULL_STANDOFF
            committed |= (phase == THROUGH) & (clear_back | ~pulling)
            retreating = pulling & ~committed
            # Hold the forward walk back until the base is near the doorway's centre line.
            advance = torch.where(retreating, -settings["through_speed"],
                                  settings["through_speed"] * (1.5 - centre_offset.abs() / 0.1).clamp(0.0, 1.0))
            # Backing out is the one leg with no lateral move: turning and
            # crossing on the way out is what walks into the panel.
            crossing = torch.where(retreating[:, None], torch.zeros_like(lateral), 1.5 * lateral)
            through_cmd = torch.cat((advance[:, None] * forward + crossing,
                                     (1.5 * yaw_error)[:, None]), -1)
            velocity = torch.where((phase == THROUGH)[:, None], through_cmd, velocity)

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
                    phase[:, None].float(), base, hinge[:, None], lever[:, None],
                    locked[:, None].float(), measured, arm_goal,
                ), -1))
            if not bool((phase < DONE).any()):
                break
    finally:
        if viewer is not None:
            viewer.close()
        if frames is not None:
            frames.close(steps)

    success = phase == DONE
    worlds = []
    for world in range(n):
        worlds.append({
            "world": world,
            "pulls": bool(pulling[world]),
            "settings": {name: float(value[world]) for name, value in settings.items()},
            "success": bool(success[world]),
            "phase": PHASES[int(phase[world])],
            "fail_reason": fail_reason[world] or None,
            "retries": int(retries[world]),
            "unlatched_s": float(unlatched_at[world]),
            "opened_s": float(opened_at[world]),
            "through_s": float(through_at[world]),
            "max_hinge": float(max_hinge[world]),
            "contact_share": {
                link_names[i]: float(touch_steps[world, i] / steps)
                for i in range(len(link_names)) if float(touch_steps[world, i]) > 0
            },
        })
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
    by_side = {}
    for label, want in (("push", False), ("pull", True)):
        group = [row for row in worlds if row["pulls"] == want]
        if group:
            by_side[label] = {"worlds": len(group),
                              "success_rate": sum(r["success"] for r in group) / len(group)}
    results = {
        "task": task.name,
        "seed": args.seed,
        "checkpoint": Path(args.checkpoint).name,
        "num_envs": n,
        "steps": steps,
        "seconds": steps * dt,
        "summary": {
            "success_rate": float(success.float().mean()),
            "by_side": by_side,
            "failures": reasons,
            "settings_terciles": terciles,
        },
        "worlds": worlds,
    }
    write_results(out / "results.json", results)
    if args.save_trajectories and trajectory:
        torch.save({
            "columns": ["phase", *[f"base_{c}" for c in ("x", "y", "z", "qx", "qy", "qz", "qw")],
                        "hinge", "lever", "latch_locked", "grip_x", "grip_y", "grip_z",
                        "target_x", "target_y", "target_z"],
            "phases": PHASES,
            "data": torch.stack(trajectory, 1).cpu(),
            "action": torch.stack(actions, 1).cpu(),
            "action_fields": commands.fields,
            "settings": {k: v.cpu() for k, v in settings.items()},
            "pulls": pulling.cpu(),
            "success": success.cpu(),
        }, out / "trajectories.pt")
    if viewer is not None:
        frame_strip(out / "run.mp4", out / "strip.jpg")

    print(f"success {int(success.sum())}/{n} ({float(success.float().mean()):.0%}) in {steps * dt:.1f} s")
    for label, stats in by_side.items():
        print(f"  {label:5s} {stats['worlds']:3d} worlds  {stats['success_rate']:.0%}")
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
