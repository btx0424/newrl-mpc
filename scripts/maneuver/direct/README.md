# Direct G1 jump turns from AnyMotion

This experiment adds position commands to the AnyTO constrained program for
G1JumpTurn90 and G1JumpTurn270. It runs without a sampling search. Use AnyMotion
commit `5c5a24ddf89998cc13be3d249146c6f9efbb98b3` in a separate environment
(tested with Python 3.13, CasADi 3.8.2 and MuJoCo 4.2.0). Run from newrl-mpc
with the G1 bundle already cooked. The paths below use this workstation's
existing solver installation. Choose a fresh output directory and an idle GPU.

```bash
set -e
source_dir=$(realpath ../../newrl/benchmark-results/anymotion-source)
solver=$(realpath -s ../../newrl/benchmark-results/anymotion-venv/bin/python)
dir=scripts/maneuver/direct
out=$(mktemp -d "$PWD/outputs/g1-direct.XXXXXXXX")
angle=270
gpu=0
printf 'stage,wall_s,exit_code\n' > "$out/timings.csv"
time_g1_stage() {
    local stage="$1"
    shift
    /usr/bin/time -q -a -o "$out/timings.csv" -f "$stage,%e,%x" "$@"
}
time_g1_stage prepare .venv/bin/python "$dir/prepare_g1.py" "$source_dir" "$out/model"
PYTHONPATH="$source_dir" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  time_g1_stage solve "$solver" "$dir/solve_g1.py" "$out/model/robot.json" "$angle" "$out/$angle"
CUDA_VISIBLE_DEVICES="$gpu" time_g1_stage raw_replay ../../newrl/.venv/bin/python "$dir/replay_g1.py" "$out/$angle"
```

The adapter retains the installed model's inertias, joint axes, ranges and
collision shapes. It reads gains, reflected armatures, effort and speed limits,
friction, action scales, and reset offsets from NewRL. AnyTO uses four support
points per foot on a plane aligned to the reset height. It approximates contact
with a friction pyramid and a touchdown impulse. The NewRL simulator resolves
contacts and implicit drives independently.

The fixed grid has 26 push, 22 flight and 44 landing commands. Each 40 ms
interval contains two independent 20 ms commands. Each command is bounded
to ±5 to match the collector. Its PD torque is limited at four 5 ms samples
using quadratic interpolation of the collocation states. The mean normalized
torque must equal the mean interpolated inverse dynamics torque over that hold.
This permits instantaneous torque error. The last command repeats for step 93.
The reference array contains the starting generalized positions of each 40 ms
interval. The solver receipt records convergence. Only evaluation.json reports
NewRL success. trace.npz contains per-step, per-world diagnostics.

Both raw solutions reached touchdown and fell in recovery. Run the deterministic
Gauss-Newton correction from a saved simulator checkpoint. It uses six leg
control knots, central differences (145 parallel worlds), and increasing
recovery horizons. The second 270° pass uses wider differences through contact.
The corrected actions are bounded by the collector and checked in simulation.
The original collocation constraints apply only to the raw solution.

```bash
export CUDA_VISIBLE_DEVICES="$gpu"
py=../../newrl/.venv/bin/python
time_g1_stage correction "$py" "$dir/correct_g1.py" "$out/$angle"
candidate="$out/$angle/corrected"
if [ "$angle" = 270 ]; then candidate="$candidate/wide"; fi
time_g1_stage corrected_replay "$py" "$dir/replay_g1.py" "$candidate"
```

For candidates with at least 32 successful trials, collect and verify in the
fresh output directory. Zero rounds disables shooting. Collection independently
enforces the minimum of 32 before writing a replay archive.

```bash
task=G1JumpTurn$angle
export CUDA_VISIBLE_DEVICES="$gpu"
py=../../newrl/.venv/bin/python
time_g1_stage collection "$py" scripts/maneuver/collect.py "$task" --initial "$candidate/actions.npz" \
    --rounds 0 --worlds 512 --out "$out/priors"
time_g1_stage relabel "$py" scripts/maneuver/relabel.py --dir "$out/priors" --tasks "$task"
for suffix in '' Sparse Shaped; do
    time_g1_stage "verify_$task$suffix" "$py" scripts/maneuver/verify.py "$task$suffix" --dir "$out/priors"
done
cat "$out/timings.csv"
awk -F, 'NR>1 {s+=$2} END {printf "Total stage time %.2f seconds\n", s}' "$out/timings.csv"
```

Run the blocks in one Bash session with GNU time installed. Each CSV row
includes interpreter startup and shutdown. The solver receipt splits out
`setup_s` within `wall_s`. The corrected receipt adds GPU-synchronized
`correction_times` for each pass, separating setup and prefix replay from
the iterations. These internal timings are already included in the CSV totals.

## Standing G1 flips

Use the same preparation block, setting `angle=stand_front360` or
`angle=stand_right360` before the solve. Both flips use 28 push commands,
26 flight commands, 38 recovery commands and one final hold. The signed
rotation is positive pitch for the front flip and positive roll for the right.
Run the correction command once, then choose the corresponding output below
in place of the turn-specific candidate and task assignments.

```bash
case "$angle" in
  stand_front360) task=G1FrontFlip; candidate="$out/$angle/corrected/wide" ;;
  stand_right360) task=G1RightFlip; candidate="$out/$angle/launch" ;;
esac
time_g1_stage corrected_replay "$py" "$dir/replay_g1.py" "$candidate"
```

The front flip uses two recovery passes. The right flip adjusts the launch
from step 18 using the reference pelvis pose during flight and upright
recovery after landing. Both are fixed open-loop sequences at execution.
Their commands exceed the current action clamps, and the front flip touches the
ground with its hands, so they no longer pass the tasks. They are kept as
`assets/maneuver_seeds/*_anymotion_actions.npz`, the starting points for
`refine_flip.py`. See "Standing G1 flip priors" in the project README.
