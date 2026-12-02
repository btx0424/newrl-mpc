# newrl-mpc: G1 box carry (plan)

Port of robokit `examples/sim_mpc/04_g1_carry.py` onto NewRL. Core NewRL changes
were developed in the newrl worktree `.claude/worktrees/mpc` (branch
`worktree-mpc`) and merged into newrl main on 2026-12-03 (`8bbdb76`).

## What the robokit task is

- Not hierarchical: sampling over all 29 G1 joint-position targets, offset from a
  reference (`ctrl_ref = qpos_ref[:, 7:36]`).
- Reference: OMOMO clip `sub3_largebox_003`, retargeted with robokit's
  interaction-mesh retargeter, robot qpos (36) + box pose (7), resampled 30 -> 50 Hz,
  padded by one horizon at the end.
- Scene: robokit G1 MJCF, 1 kg cuboid fit to the OMOMO box mesh, `dt=0.02`,
  implicitfast, 5 solver iterations. Explicit contact pairs only: feet/hands-floor,
  box-floor, box against added capsules (forearm, wrist, shin, thigh, torso), feet, hands.
- Planner (MPPI/CEM hybrid): 2048 samples, 40-step horizon (0.8 s), knots every
  5 steps, replan every 5 steps (0.1 s), up to 16 iterations per plan (stop when the
  best draw improves < 0.01 once), linear interpolation, first knot fixed,
  std 0.05 growing 2x along the horizon, per-iteration decay 0.1^(1/16), weighted
  mean of the 20% elites, sample 0 = current plan, moved plan validated with a
  best-draw fallback, knots shifted on replan.
- Cost per step: weighted tangent-space qpos error norm (pelvis pos x3, robot
  rot/joints x1, box pos x3, box rot x1), averaged over the horizon, terminal scale 1.
- Pass: mean pelvis error <= 10 cm, lowest pelvis >= ref min - 10 cm, final box
  within 10 cm of its goal.

## Phases

### 0. Reference export (newrl-mpc, runs in robokit's environment)
`scripts/export_robokit_carry.py` (uv inline-script deps on robokit) writes an
npz to a local cache (not committed; OMOMO data stays out of the repo):
qpos_ref at 50 Hz, robokit joint names, box half-extents, box pose converted to
the cuboid-centre frame, start state. Remap joints by name to NewRL's G1 on load.

### 1. Task in newrl-mpc
- Env preset `newrl_mpc:G1Carry`: NewRL G1 + `BoxConfig` (half-extents, 1 kg)
  in `objects`, plane terrain, no perturbations/randomization/variants,
  `JointPosition(scale=1.0)` (target = nominal + action), control_dt 0.02.
- `CarryTrackingMDP`: reference index `motion_t` in `mdp_state`, deterministic
  reset to frame 0 (robot + box poses from the reference), reward groups
  `tracking` (negative weighted error, per term so logs show pelvis/joints/box),
  termination on fall. Pure evaluation; reference advances in `_advance_task_state`.
- Checks: asset/robot discovery, a 5-step `newrl play`, and replaying the reference
  joint targets open-loop to confirm the scene and joint mapping behave sensibly.

### 2. Planner in newrl-mpc (torch, one file + config)
- Two `StatelessEnvironment`s with the same config: `executor` (B worlds) and
  `planner` (B x S worlds, instance-major). Each plan tiles the executor
  checkpoint into the planner via `sim_state[ids]`.
- Knot sampling/interpolation/shift, elite weighting, early stop, validation +
  best-draw fallback as above; actions = reference joints + offset - nominal.
- Cost = -sum of reward over valid rows / horizon; terminal row scaled.
- `scripts/carry.py`: closed loop over the clip, prints the robokit pass check,
  saves the rollout for `newrl` playback.

### 3. NewRL core (worktree)
- Cross-env checkpoint tiling: a test that a checkpoint row tiled into an
  environment with more worlds (same config) reproduces the source world's
  rollout exactly, plus docs; validation error for object variants.
- Profile `rollout_action_sequence` at 2048 worlds x 40 steps. If Python/output
  overhead dominates, add a lean path (rewards + validity only, no per-step
  output clones; optionally capture the whole horizon).
- Contact filtering, only if Phase 1 shows the G1 collision set misbehaves:
  per-shape pair filtering for robot-floor and robot-box contacts.

### Later
- Hierarchical (sumo-style) tasks: command injection into a frozen low-level
  policy. Not needed for this task.

## Status (2026-12-02)

Phases 0-2 done; Phase 3 tiling test + docs done in the worktree (uncommitted).
Full clip, 2048 samples, one run each (robokit baseline: pass, 5 s):

| G1 gains | substeps | result | box lift / goal | time | s/plan |
|---|---|---|---|---|---|
| mjlab | 4 | FAIL | 9 cm / 48 cm | 139 s | 2.15 |
| robokit (kp 500, armature 1) | 4 | pass | 68 cm / 1.4 cm | 43 s | 0.65 |
| robokit | 2 | pass | 68 cm / 3.6 cm | 24 s | 0.36 |
| robokit | 1 | pass | 69 cm / 2.1 cm | 15 s | 0.24 |

Physics dominates at 2047 worlds (~3.5 ms GPU per substep with 30/40 solver
iterations); Python/MDP overhead is ~0.7 ms per step.

Explained 2026-12-02: solver iterations 5/10 were slower only because MuJoCo Warp
`wp.printf`s an overflow warning per world from the GPU when a world hits the
iteration cap (868k lines in one 2047-world benchmark). With
`mjw_model.opt.warn_overflow = 0`, climb at 2047 worlds, 1 substep, 5/10 costs
1.5 ms/step (physics 1.2, MDP 0.2), vs 4.5 ms/step at 2 substeps, 30/40. The MDP
also had two host syncs per step from `SiteTracking` (fixed: device tensors cached
in `_initialize`). End to end, climb with robokit gains: 9 s (robokit 4 s, before
20 s); mjlab G1: 27 s (before 54 s); both pass. Logs `outputs/logs/c5_*`.
Per plan, ~25% goes to scoring the moved plan on the 1-world executor, which is
launch-bound (~0.8 ms/step). The capture_while solver loop runs until the slowest
world converges (mean 6.9, max 17 iterations at a 30 cap).

### Realistic (mjlab) G1, 2 substeps, 2048 samples

"noise" = `--torque-std 1.5 --relative-stop 0.01 --min-iterations 3`.
Feedforward from `scripts/export_feedforward.py` (target += torque / stiffness).
Logs in `outputs/logs/`.

| run | result | pelvis err | box err | lift / goal | time |
|---|---|---|---|---|---|
| plain | FAIL | 18.6 cm | 46.7 cm | 11 / 41 cm | 67 s |
| arm+waist ff (no contact) | FAIL | 39.5 | 68.9 | 7 / 77 | 55 s |
| noise | FAIL | 17.9 | 41.8 | 55 / 43 | 61 s |
| arm+waist ff + noise | FAIL | 31.7 | 42.2 | 14 / 26 | 56 s |
| all-joint stance ff + noise | FAIL | 18.0 | 33.4 | 58 / 19 | 52 s |
| **leg stance ff + noise**, seeds 0-3 | **pass 4/4** | 5.8-6.9 | 8.5-9.3 | 57-64 / 5.3-7.7 | 62-69 s |
| leg+arm stance ff + noise | pass | 6.6 | 8.8 | 58 / 7.5 | 65 s |

Diagnosis (`scripts/analyze_rollout.py`): with noise alone the robot lifts the box
but the pelvis sinks ~23 cm under the load and the box drops; leg stance
feedforward fixes that. Waist feedforward (up to 36 N m, > 1 rad of target
offset at kp 28.5) is what breaks the all-joint variant. The box rides ~10 cm
below the reference; box-in-pelvis error stays ~10-13 cm.

Next: speed (~1 s/plan, 13x robokit), box height, and the hierarchical route.

### G1 climb (robokit `03_g1_climb`), 2 substeps, 2048 samples

`scripts/export_robokit_climb.py` -> `data/g1_climb_reference.npz`; `scripts/climb.py`.
Task `G1Climb`: pelvis/joint state tracking plus feet/palm site positions (weight 10,
squared, as robokit's `SensorTask`); two static cuboids via `BoxesTerrainConfig`.
Pass: pelvis error <= 10 cm and <= 0.5 rad mean, lowest pelvis >= 0.5 m, final
height within 10 cm of the reference (1.48 m). Logs `outputs/logs/c*.log`.

| run | result | pelvis err | lowest / final | time | s/plan |
|---|---|---|---|---|---|
| robokit itself (kp 500, 1 step) | pass | 2.4 cm, 0.06 rad | 0.89 / 1.47 m | 4 s | - |
| robokit gains | pass | 2.8 cm, 0.08 rad | 0.90 / 1.47 m | 20 s | 0.28 |
| mjlab, plain planner | pass | 3.8 cm, 0.13 rad | 0.88 / 1.47 m | 54 s | 0.75 |
| mjlab + noise, seeds 0-2 | pass 3/3 | 4.1-4.8 cm, 0.14-0.16 rad | 0.88 / 1.41-1.48 m | 65-67 s | 0.91-0.93 |

Unlike the carry, climbing needs no feedforward or noise scaling with mjlab's G1:
there is no payload, and contacts with the boxes support the body.

### Steel solver (2026-12-02), mjlab G1, 2 substeps, 2048 samples

`--solver steel --steel-iterations N` (articulation_constraint_max 512: the default
128 overflows from the first step and drops constraints). "patches" = Steel's
persistent friction patches with every world's anchors cleared before each control
step (experiment wrapper, not in NewRL); NewRL itself selects point friction.
Carry uses leg feedforward + scaled noise; climb the plain planner. Logs `outputs/logs/s*.log`.

| task | friction | iters | result | key errors | s/plan |
|---|---|---|---|---|---|
| climb | point | 12 | pass | pelvis 3.9 cm | 0.78 |
| climb | patches | 12 | pass | pelvis 4.3 cm | 0.82 |
| climb | (MuJoCo 30/40) | - | pass | pelvis 3.8 cm | 0.70 |
| carry | point | 12 | FAIL | pelvis 16.1 cm | 1.18 |
| carry | point | 50 | FAIL | pelvis 14.3, box 30.8 cm from goal | 4.02 |
| carry | patches | 12 | FAIL (barely) | pelvis 7.3, box 10.6 cm from goal | 1.32 |
| carry | patches | 25 | pass | pelvis 5.9, box 3.6 cm from goal | 2.22 |
| carry | patches | 50 | pass | pelvis 5.6, box 3.8 cm from goal | 3.88 |
| carry | (MuJoCo 30/40) | - | pass | pelvis 6.9, box 7.7 cm from goal | 0.95 |

Horizon fidelity (`scripts/solver_fidelity.py`): from the run's own executor
checkpoints every 0.5 s, 256 draws x 40 steps vs the same solver at 200 (Steel) /
100 (MuJoCo) iterations. rank = Spearman of draw costs; top20 = elite overlap.

| setting | climb rank / top20 | carry rank / top20 | climb pelvis err |
|---|---|---|---|
| Steel point 4 / 12 / 50 | 0.90/0.77, 0.97/0.88, 0.99/0.97 | - | 1.4 / 0.3 / 0.1 cm |
| Steel patches 4 / 12 / 25 / 50 | 0.94/0.83, 0.99/0.93, 1.00/0.96, 1.00/0.97 | 0.81/0.63, 0.95/0.83, 0.97/0.89, 0.99/0.92 | 1.3 / 0.5 / 0.2 / 0.1 cm |
| MuJoCo 2 / 5 / 10 / 30 | 0.25/0.31, 0.86/0.73, 0.99/0.95, 1.00/1.00 | - | 6.2 / 1.1 / 0.1 / 0.0 cm |

Open-loop hold checks (robokit gains) found two physics problems: point friction
creeps under sustained load at any iteration count (climb palm slides 12 cm in
0.8 s; MuJoCo and patches hold), and Steel lets the climb pose collapse at
sim_dt <= 0.0067 s (3+ substeps) with or without patches, while MuJoCo holds at
every dt and Steel holds at 0.01-0.02 s. Not yet explained. Runs are not
bit-reproducible (deterministic=False): open-loop replay of a run's actions
leaves it after ~100 steps, so the fidelity study uses saved checkpoints.

### Core options applied (2026-12-02)

NewRL worktree: `SteelSimConfig(friction="patches")` (anchors cleared at the start of
each control step, inside the physics graph), `SolverCapacityError` on Steel
constraint overflow (with the NaN guard), `MujocoSimConfig.warn_overflow=False` by
default, and a test that a checkpoint restores into different solver settings.
Project: `SamplingMPC(planner_config=...)` scores the moved plan on the planner
model; shared flags in `src/newrl_mpc/solvers.py` (Steel friction defaults to
patches). Validation, mjlab G1, executor 2 substeps (logs `outputs/logs/v*.log`):

| task | executor | planner | seeds | result | s/plan |
|---|---|---|---|---|---|
| climb | Steel 12, patches (core) | same | 0 | pass, 4.3 cm | 0.84 |
| carry | Steel 25, patches (core) | same | 0-2 | 2/3 pass (s0: box 11.7 cm from goal) | 2.3-2.9 |
| climb | MuJoCo 30/40 | 1 substep, 10/10 | 0 | pass, 3.7 cm | 0.38 (vs 0.70) |
| carry | MuJoCo 30/40 | 1 substep, 10/10 | 0-2 | 0/3 (pelvis 16-23 cm) | 0.46-0.57 |
| carry | MuJoCo 30/40 | 2 substeps, 10/10 | 0-2 | 3/3 pass, box 5.9-7.4 cm from goal | 0.70-0.84 (vs 0.95) |

The carry tolerates fewer iterations but not a coarser planner time step; the
climb tolerates both.

## Open decisions (defaults in brackets)
- Physics step: [sim_dt 0.005 x 4 substeps] vs robokit's single 0.02 step.
- Planner fidelity: [robokit's variant minus coarse-to-fine stages, replicas,
  wide draws and iLQR].
