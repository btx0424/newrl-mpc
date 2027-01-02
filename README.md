# newrl-mpc

Sampling-based MPC on [NewRL](../../newrl)'s stateless environment, porting two of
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

`pyproject.toml` installs NewRL from `../../newrl` (main at or after commit
`8bbdb76`, which has the Steel friction patches and solver capacity errors) and
newton from `../../newton`; adjust these paths for your checkouts.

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

## Stationary maneuver priors

The pipeline uses five action seeds in `assets/maneuver_seeds/`. They were
produced from AnyMotion commit `5c5a24ddf89998cc13be3d249146c6f9efbb98b3`
and refined by shooting in NewRL. AS2 forward jump adapts the in-place AS2
solution to its forward target. The seeds are already executable controls,
not raw AnyMotion trajectories. The generator starts from these saved controls.
It does not rerun AnyMotion trajectory optimization or reconstruct its original
control-conversion search. No BlinkMimic tracking is involved. For a new
maneuver, supply a time-aligned action seed via `collect.py --initial` and
provide an appropriate task and scoring setup.

The generator re-optimizes each seed in the native `ManeuverMDP`, evaluates
fresh resets, records 32 successful action trajectories with simulator and MDP
checkpoints, creates sparse and shaped reward variants, and verifies start,
midpoint and final checkpoints. All rollouts for a task use one optimized
open-loop action sequence, so the priors have limited action diversity. Each
archive has an accompanying JSON and a summary reporting its success rate.
The `--rounds 0` option skips shooting and recollects the bundled controls.

Install this project in its environment as above. NewRL must include the maneuver presets and prior-state reset implementation
(commit `5c8883c` or a compatible descendant). Generate the priors
on a free GPU, for example

```sh
cd /path/to/newrl-projects/newrl-mpc
source ../../newrl/.venv/bin/activate
CUDA_VISIBLE_DEVICES=1 scripts/maneuver/generate.sh outputs/maneuver_priors --worlds 512 --rounds 100
```

The output directory is ignored by Git. Use `python scripts/maneuver/collect.py
--help` for a single task. Pass `--initial` to override its seed, `--seed` to
change its random seed, and `--out` to select a destination. Use
`python scripts/maneuver/verify.py TASK --dir outputs/maneuver_priors` to
repeat checkpoint verification. Sparse and shaped variants use the same
recorded simulator transitions with their rewards recomputed by
`scripts/maneuver/relabel.py`.

Train SAC RLPD with the archive matching the selected task

```sh
cd /path/to/newrl-projects/newrl-mpc
source ../../newrl/.venv/bin/activate
task=G1JumpTurnSparse
prior_dir="$PWD/outputs/maneuver_priors"
CUDA_VISIBLE_DEVICES=1 newrl train task="$task" algo=sac \
  algo.prior_data="$prior_dir/$task.pt" \
  algo.prior_data_ratio=0.4 algo.prior_reset_probability=0.5 \
  task.num_envs=2048 iterations=2000 logger.enabled=true logger.mode=online
```

Choose `AS2Maneuver`, `AS2ForwardJump`, `AS2Backflip`, `G1Maneuver`, `G1JumpTurn`, `G1FrontFlip` or `G1RightFlip`, and
optionally append `Sparse` or `Shaped`. The shaped preset assumes SAC's
`gamma=0.99`. To compare replay without prior-state resets, set
`algo.prior_reset_probability=0`. To train online SAC, omit `algo.prior_data`
and set the reset probability to zero. Set `WANDB_API_KEY` securely in the
shell or use an existing W&B login. The native and prior-start success curves
are logged separately. These commands do not establish learning performance.

For playback, for example

```sh
python scripts/view_prior.py outputs/maneuver_priors/G1JumpTurnSparse.pt \
  --task G1JumpTurnSparse --world 0 --viewer browser
```

The viewer restores saved checkpoints without re-executing actions.

Pass a folder to browse every archive in it. The browser's Prior dropdown
switches archives; the viewer restarts on the same port and the page reloads.
The task is inferred from each archive name, Sparse and Shaped duplicates are
skipped unless `--variants` is given, and archives that this NewRL cannot
replay are skipped with a message. `--viewer mp4` renders each archive to a file.

```sh
python scripts/view_prior.py ../../jump-priors/native-recovery/complete --world 3
```

`AS2Backflip` and its Sparse and Shaped variants use a stationary-start
Q2Q_back360 solution from AnyMotion commit `5c5a24ddf89998cc13be3d249146c6f9efbb98b3`.
The bundled action seed was converted from the saved AnyMotion packet and
refined with 200 rounds of native shooting. Recreate the initial conversion with
`python scripts/maneuver/convert_as2_backflip.py assets/maneuver_seeds/AS2Backflip_anymotion_packet.npz OUTPUT.npz`;
pass that output to `collect.py AS2Backflip --initial OUTPUT.npz` for fresh shooting.
The AnyMotion solve omitted non-colliding display meshes; collision geometry
and dynamics were retained. See the saved receipt and prior search logs.
The initial prior passed the task reward but had non-foot ground contact in
17 of 32 audited rollouts. A contact-aware refinement passed 512/512 fresh
resets with no detected non-foot ground contact. Its verified archives are in
`outputs/maneuver_priors/backflip_contact_clean/` and its seed is
`assets/maneuver_seeds/AS2Backflip_contact_clean_actions.npz`. The task reward
does not itself reject non-foot contact.
The contact-aware search used 512 worlds and 200 rounds, starting from the
initial optimized `AS2Backflip_actions.npz`; its experimental script and log
are saved next to the clean archives. Recollect its candidate with `collect.py`
and `--rounds 0`, then relabel and verify as above.

## G1 additional jump turns

`G1JumpTurn90` and `G1JumpTurn270` turn +90 and +270 degrees, respectively,
from a stationary stance. Append `Sparse` or `Shaped` for those reward variants.
The 270-degree target measures accumulated rotation, so it differs from -90.

The bundled 90-degree seed was refined from an AnyMotion trajectory; 511 of
512 fresh resets succeeded. Its three checkpointed priors are in
`outputs/maneuver_priors/`. Recreate the initial action seed from the saved
packet with `python scripts/maneuver/convert_g1_turn.py 90 PACKET OUTPUT`,
then refine it with `collect.py G1JumpTurn90 --initial OUTPUT`.

The bundled 270-degree seed comes from [actuator-aware AnyMotion and
deterministic recovery correction](scripts/maneuver/direct/README.md).
It passed 331 of 512 stationary resets with zero shooting rounds. The three
270-degree archives are in `outputs/maneuver_priors/`. Use
`python scripts/maneuver/collect.py G1JumpTurn270 --rounds 0 --out NEW_DIR`
to collect directly. The separate 90-degree experiment passed 354 of 512
resets and lives under `outputs/g1-direct/priors/` alongside the 270-degree
experiment. The original 90-degree seed remains the default.

### Forward jump prior

`G1JumpForward` jumps 1 m ahead. `direct/solve_g1.py MODEL stand_jump OUT --forward 1.0`
solves the trajectory, and `refine_forward.py` searches its flight commands for a seed
that lands near the goal in NewRL. `collect.py` then fits a recovery to each reset
from the bundled seed.

```bash
py=../../newrl/.venv/bin/python
"$py" scripts/maneuver/collect.py G1JumpForward --worlds 512 --rounds 0 --out NEW_DIR
```

### Standing G1 flip priors

`G1FrontFlip` and `G1RightFlip` must turn a full 360 degrees in the air, touch
the ground only with the feet, and stand facing forward for two seconds.
`refine_flip.py` searches for a seed that meets this within the action clamps.
It starts from the [direct AnyMotion solutions](scripts/maneuver/direct/README.md),
kept as `assets/maneuver_seeds/*_anymotion_actions.npz`. Those commands exceed
the clamps and fail the current tasks when used directly.

```bash
py=../../newrl/.venv/bin/python
"$py" scripts/maneuver/refine_flip.py G1FrontFlip --rounds 240 --seed 2 --sigma .25 \
    --initial assets/maneuver_seeds/G1FrontFlip_anymotion_actions.npz --out NEW_SEED.npz
```

The bundled right-flip seed came from the same search with `--seed 1 --sigma .35`,
before the balance term was added to its score, so a new search gives a different
seed. Search results depend on the random seed; try several.

`collect.py` then fits a recovery to each reset. From the bundled seeds, 473 of
512 front flips and 310 of 512 right flips succeeded. Each archive keeps 32.

```bash
set -e
out=$(mktemp -d "$PWD/outputs/flips.XXXXXXXX")
for task in G1FrontFlip G1RightFlip; do
    "$py" scripts/maneuver/collect.py "$task" --worlds 512 --rounds 0 --out "$out"
    "$py" scripts/maneuver/relabel.py --dir "$out" --tasks "$task"
    for suffix in '' Sparse Shaped; do
        "$py" scripts/maneuver/verify.py "$task$suffix" --dir "$out"
    done
done
```

### All G1 priors

`../../jump-priors/native-recovery/complete` holds the current archives of
`G1Maneuver`, the three jump turns and both flips. Browse them with the folder
command above.

### Reproducible G1Jump and G1JumpChain priors

`assets/maneuver_seeds/G1Jump_demonstrations.npz` holds the start states and
actions of 128 single jumps: 32 each of 90, 180 and 270 degree turns in place and
1 m forward jumps. `jump_prior.py` replays them with deterministic physics, which
takes under a minute and gives the same tensors every time. NewRL's
`jump_chain_prior.py` then relabels them for `G1JumpChain`.

```bash
set -e
py=/path/to/venv/bin/python   # needs newrl, newton, and the versions below
demos=assets/maneuver_seeds/G1Jump_demonstrations
out=NEW_DIR
"$py" scripts/maneuver/jump_prior.py build "$demos.npz" "$out/G1Jump.pt"
"$py" ../../newrl/scripts/jump_chain_prior.py "$out/G1Jump.pt" "$out/G1JumpChain.pt"
"$py" scripts/maneuver/jump_prior.py hash --reference "$demos.json" "$out/G1Jump.pt" "$out/G1JumpChain.pt"
```

All 128 should succeed on replay and pass the converter's strict check in both
roles. The JSON file holds the expected content hashes and the versions behind
them. Ordinary file hashes differ between identical archives. Newton promises
repeatable results only for one GPU model and one set of versions, so a different
setup may give a different hash.

`build` refuses a G1 model other than the one the jumps were frozen with. Cached
robot bundles are not rebuilt when their recipe changes, and a model with other
foot contacts makes every jump fail.

The demonstrations came from `collect.py` with seeds 7, 8 and 9, 512 worlds and
`--rounds 0`, using `--full-turn 90`, `180` and `270` for the turns. They were
pooled with `pool_jumps.py`, replayed, and reduced to the first 32 of each kind that
passed the strict check in both roles. This is a selected set: among the replayed
180 degree turns, only 46 of 83 passed. `collect.py` itself is not reproducible, even
with a fixed seed, so running it again gives different jumps. To use new ones,
freeze a pooled `G1Jump` archive with `jump_prior.py freeze ARCHIVE.pt NEW.npz`.

Earlier `G1Jump.pt` archives hold different jumps, so training results that used them
are not directly comparable with results from this set.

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

## Go2 jumping

Robokit's `12_go2_jump.py`: a Unitree Go2 makes four 40 cm jumps, landing each
foot inside a 10 cm circle.

```sh
.venv/bin/python scripts/make_go2_schedule.py        # once: data/go2_jump_schedule.npz
.venv/bin/python scripts/jump.py --seed 0            # 8 s closed loop; prints robokit's landing check
```

Its robot is the project's `newrl_mpc:go2` recipe; the Menagerie model is fetched
from the pinned commit and given robokit's jump-scene edits (see `src/newrl_mpc/go2.py`).
It passes on seeds 0-5. The scene tuning is what makes the jumps work: `PLAN.md`
lists each setting and the ablations. `--record-plans` works, but
`scripts/view.py` does not yet support this task.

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

### JumpTurn commands and hindsight replay

Fresh JumpTurn resets sample 90–180 degrees. Shooting pins the command to
180 degrees for the bundled seed. Prior resets keep that command and restore
the first qualified touchdown angle when a landing has already occurred.

The JumpTurn training presets read `jump-priors/native-recovery/complete/G1JumpTurn.pt`
under the workspace root. From newrl-mpc with NewRL activated, collect fresh
demonstrations from the bundled action sequences. The collector uses the AnyMotion-derived controls
through step 65. It optimizes leg commands separately for each initial state
using a 30-step planning horizon and 16 candidates. It then executes each
frozen sequence from its original reset and keeps up to 32 successes.
Every retained trajectory must reach step 193 with at least 100 consecutive
stable steps. The .pt file contains all sequences. The .npz file exports
only the first successful sequence. Short seeds always use this recovery
search. The rounds setting controls whole-trajectory shooting for full seeds.

```bash
out="$(realpath ../..)/jump-priors/native-recovery/complete"
for task in G1JumpTurn G1JumpTurn90 G1JumpTurn270; do
  python scripts/maneuver/collect.py "$task" --rounds 0 --out "$out" || exit 1
done
python scripts/maneuver/relabel.py --dir "$out" --tasks G1JumpTurn G1JumpTurn90 G1JumpTurn270
```

SAC, Qflex, LQL and HQL recompute rewards once on load from the recorded
action, decision-time MDP checkpoint and successor physical fields. These
include body poses, loaded feet, joint velocities and last-substep torques.
Weights and terms that use these inputs can change without new collection.
Older archives without torques need fresh collection for the energy term.
Reward relabeling preserves observations, goals and episode boundaries.
Changes to those may require separate conversion or fresh collection.

For any JumpTurn variant, add `algo.her_ratio=0.5` to attempt touchdown
relabeling on half the online samples. SAC leaves demonstrations unchanged.
See NewRL's `docs/maneuver.md` for eligibility and diagnostics.

### G1 full-range jump turns

G1JumpTurnFullSparse uses 193 control steps at 50 Hz. The pooled archive uses the same
number of successful demonstrations from each angle, limited by the smallest shard.
The task requires 100 consecutive stable steps at the end. Flight, height,
rotation and position pay once at first qualifying touchdown. Recovery and
overall success pay at the horizon. Both hindsight replay and rotation
scoring use the accumulated angle at touchdown.

Regenerate from this project directory with NewRL activated. Keep these
archives separate from the earlier 93-step task. The command observation
now includes touchdown rotation.

```bash
out="$(realpath ../..)/jump-priors/native-recovery/complete"
for angle in 90 180 270; do
  seed=G1JumpTurn$angle
  if [ "$angle" = 180 ]; then seed=G1JumpTurn; fi
  python scripts/maneuver/collect.py "$seed" --full-turn "$angle" --rounds 0 --out "$out/$angle" || exit 1
  python scripts/maneuver/verify.py G1JumpTurnFullSparse --dir "$out/$angle" || exit 1
done
python scripts/maneuver/pool_turns.py "$out"
```
