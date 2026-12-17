# newrl-mpc

Sampling-based MPC on [NewRL](../newrl)'s stateless environment, porting two of
robokit's `examples/sim_mpc` tasks for a Unitree G1:

- `04_g1_carry.py`: track a retargeted OMOMO clip (`sub3_largebox_003`) to pick up,
  carry and set down a 1 kg box.
- `03_g1_climb.py`: track retargeted mocap (`mocap_climb_seq_1`) to climb a 0.7 m
  box on hands and knees from a low step.

## Setup

```sh
uv venv --python 3.13
uv pip install -e .
```

`pyproject.toml` installs NewRL from `../newrl` (main at or after commit
`8bbdb76`, which has the Steel friction patches and solver capacity errors) and
newton from `../newton`; adjust these paths for your checkouts.

The scripts read the references from `data/`, which is not in version control.
Export them as below or copy `data/` from a machine that has them.

## Reference

The reference is exported from robokit, in robokit's environment. The OMOMO data
and the export stay in the ignored `data/` directory.

```sh
uv run --with socksio scripts/export_robokit_carry.py   # writes data/g1_carry_reference.npz
uv run --with socksio scripts/export_robokit_climb.py   # writes data/g1_climb_reference.npz
```

(`socksio` is only needed behind a SOCKS proxy.)

## Viewing executable prior trajectories

The generated jump priors live in the workspace directory
[../../jump-priors](../../jump-priors). The `.pt` files are NewRL replay
archives with one exact simulator and MDP checkpoint per decision step. The
adjacent `.json` files describe the archive.

Use `scripts/view_prior.py` to inspect a saved sequence in the browser timeline
or render it to an MP4.

```sh
PYTHONPATH=../../newrl/src:src \
  ../../newrl-projects/newrl-algos/.venv/bin/python scripts/view_prior.py \
  ../../jump-priors/Q2Q_jump.pt --task AS2LocoFlat --world 0 --viewer browser

PYTHONPATH=../../newrl/src:src \
  ../../newrl-projects/newrl-algos/.venv/bin/python scripts/view_prior.py \
  ../../jump-priors/stand_jump.pt --task G1LocoFlat --world 3 \
  --viewer mp4 --output /tmp/g1_jump.mp4
```

The viewer restores each checkpoint directly, so playback shows the recorded
trajectory without reset randomization or action re-execution.

## Run

```sh
.venv/bin/python scripts/export_feedforward.py             # holding torques -> data/g1_carry_feedforward.npz
# mjlab G1 (realistic gains), usually passes with the defaults (6/8 runs; runs are
# not bit-reproducible): leg stance feedforward,
# --torque-std 1.5 noise floor, --relative-stop 0.01, --min-iterations 3
.venv/bin/python scripts/carry.py
.venv/bin/python scripts/carry.py --robot robokit --feedforward none   # robokit's kp=500 / armature=1 gains
.venv/bin/python scripts/analyze_rollout.py outputs/carry_rollout.npz   # per-second error breakdown
.venv/bin/python scripts/carry.py --open-loop              # replay reference targets, no planning
.venv/bin/python scripts/carry.py --seconds 1 --samples 256   # quick smoke run
```

The script prints robokit's pass check (mean pelvis error <= 10 cm, no fall,
box within 10 cm of its goal) and writes poses to `outputs/`.

```sh
.venv/bin/python scripts/climb.py                    # mjlab G1 (passes)
.venv/bin/python scripts/climb.py --robot robokit    # robokit's gains
.venv/bin/python scripts/climb.py --open-loop        # replay reference targets, no planning
```

`climb.py` prints robokit's climb check (mean pelvis error <= 10 cm and <= 0.5 rad,
lowest pelvis >= 0.5 m, final height within 10 cm of the reference).

## Solvers and planner model

Both scripts share the solver flags in `src/newrl_mpc/solvers.py`. The executed
system defaults to MuJoCo Warp, 2 substeps of 0.01 s and 30/40 iterations.

```sh
--solver steel --steel-iterations 25          # Steel; friction patches by default
--steel-friction point                        # Steel point friction (creeps; carry fails)
--planner-substeps 1 --planner-solver-iterations 10 10   # cheaper planner model only
```

`--planner-*` flags give the planner a cheaper model of the same scene and task;
the executor, which the pass check grades, keeps the full settings. The moved
plan is then scored on the planner model so it is compared with the draws on
one model. Each run also saves executed actions and executor checkpoints
(`<output>.checkpoints.pt`), which `scripts/solver_fidelity.py` uses to compare a
setting's horizon predictions and draw ranking with a converged reference.

## Viewing the plans

Run with `--record-plans` to save `<output>.trajectory.npz`: the executed model
coordinates every control step, and at every plan the body poses the planner
expected over its horizon (from one extra rollout of the executed plan on the
planner model, about one 40-step single-world rollout per plan). Then:

```sh
.venv/bin/python scripts/climb.py --record-plans --output outputs/climb.npz
.venv/bin/python scripts/view.py outputs/climb.trajectory.npz --lookahead 0.4
```

and open the printed URL. The solid robot (and box) is the executed state; the
cyan ghost is where the plan in force expected it to be `--lookahead` seconds
later (0: now); cyan points trace that plan's pelvis over its horizon and green
points the reference pelvis over the same window. Scrub the timeline to step
through plans. The viewer uses NewRL's browser front end: build it once per
checkout with `npm --prefix viewer ci && npm --prefix viewer run build`.

## Layout

- `src/newrl_mpc/planner.py`: `SamplingMPC`, the robokit SimMPC update (elite
  temperature, softmax mean, std refit and decay, early stop, validated plan with
  best-draw fallback, knot shift) in torch.
- `src/newrl_mpc/tasks.py`: `G1Carry` and `G1Climb` presets, `ReferenceTrackingMDP`,
  robokit's `StateTask` and `SensorTask` costs as `StateTracking` and
  `SiteTracking`, the carried box, `BoxesTerrainConfig` and `g1_robokit_gains`.
- `src/newrl_mpc/solvers.py`: executor and planner solver settings from the command line.
- `src/newrl_mpc/recording.py`: `TrajectoryRecorder` for `--record-plans`; `scripts/view.py` replays it.
- Presets: `task=newrl_mpc:G1Carry`, `task=newrl_mpc:G1Climb`,
  `robot=newrl_mpc:G1RobokitGains`.
