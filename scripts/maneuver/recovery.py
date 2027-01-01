"""Optimize open-loop G1 landing controls for each recorded initial state."""

from dataclasses import replace

import torch
from tensordict import TensorDict


@torch.no_grad()
def optimize_recovery(env, seed, base, bound, *, first=65, block=3, candidates=32):
    """Search from each real reset with short overlapping simulator rollouts.

    Each search commits a block of leg commands and retains the remaining
    trajectory as a warm start. Collection runs the frozen sequence again
    from the original reset without feedback or intermediate restores.
    """
    n, device = env.num_envs, env.device
    feet, _ = env.scene.entities["robot"].find_bodies("(left|right)_ankle_roll_link")
    goal = env.mdp.goal
    controls = seed.expand(n, -1, -1).clone()
    planner = type(env)(replace(env.config, num_envs=n*candidates))
    planner.reset()
    index = torch.arange(n, device=device).repeat(candidates)
    batch = torch.arange(n, device=device)

    def step(world, action):
        return world.step_(TensorDict({"action": action.contiguous()}, [world.num_envs]))["next"]

    for t in range(first):
        step(env, controls[:, t])
    for start in range(first, len(seed), block):
        length = min(30, len(seed)-start)
        sim, mdp = env.snapshot()
        planner.restore(sim[index], mdp[index])
        scale = torch.rand(candidates*n, 1, device=device).square() * .55
        scale[:n] = 0
        delta = torch.randn(candidates*n, 12, device=device) * scale
        # Coherent ankle corrections change the support moment without twisting the feet.
        ankle = delta[n:5*n, 4:6].clone()
        delta[n:5*n] = 0
        delta[n:5*n, 4:6] = ankle
        delta[n:5*n, 10:12] = ankle
        score = torch.zeros(candidates*n, device=device)
        ended = torch.zeros(candidates*n, dtype=torch.bool, device=device)
        for j in range(length):
            action = controls[index, start+j]
            action[:, :12] += min(1., (j+1)/4) * delta
            out = step(planner, action.clamp_(-bound, bound))
            state = planner.mdp_state
            pose = out["physical_state", "robot", "body_pose_w"][:, base]
            xy = (pose[:, :2] - state["maneuver_origin"][:, :2] - pose.new_tensor(goal.displacement)).norm(dim=-1)
            tilt = pose[:, 3:5].norm(dim=-1)
            # Full-range turns command a sampled angle instead of the nominal one.
            commanded = state["maneuver_target_rotation"][:, 0] if "maneuver_target_rotation" in state.keys() else goal.rotation
            yaw = (state["maneuver_rotation"][:, 0] - commanded).abs()
            vel = out["observation", "privileged"][:, :3].norm(dim=-1)
            if goal.heading_tolerance is not None:
                # A flip may land off its origin. Balance over the feet, a standing G1's pelvis
                # being 5 cm ahead of its ankles, and only then correct the position.
                lean = pose[:, :2] - out["physical_state", "robot", "body_pose_w"][:, feet, :2].mean(1)
                xy = (xy - .1).clamp_min(0) + (lean - lean.new_tensor((.05, 0.))).norm(dim=-1)
                x, y, z, w = pose[:, 3:7].unbind(-1)
                yaw = yaw + 2*torch.atan2(2*(w*z + x*y), 1 - 2*(y.square() + z.square())).abs()
            if start+j < len(seed)-1:
                ended |= out["done"][:, 0]
            score += 4*xy + 4*tilt + yaw + .15*vel + 2*(pose[:, 2]-.78).abs()
            if start+j >= len(seed)-goal.stable_steps:
                score += 20*(state["maneuver_stable_steps"][:, 0] == 0)
        score += 7*vel + 2*delta.square().mean(-1)
        score += 200*ended
        if start+length == len(seed):
            score -= 200*((out["reward", "task"][:, 0] > 0) & ~ended).float()
        pick = score.nan_to_num(nan=1e6).view(candidates,n).argmin(0)*n + batch
        ramp = torch.arange(1, len(seed)-start+1, device=device).clamp_max(4)/4
        controls[:, start:, :12] += ramp[None,:,None]*delta[pick,None]
        controls.clamp_(-bound, bound)
        for t in range(start, min(start+block,len(seed))):
            step(env, controls[:, t])
        print("recovery", start, "stable", int((env.mdp_state["maneuver_stable_steps"]>0).sum()),flush=True)
    return controls
