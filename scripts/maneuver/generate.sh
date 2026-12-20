#!/usr/bin/env bash
set -euo pipefail
# Run from the newrl-mpc repository root with its Python environment activated.
output_dir="${1:-outputs/maneuver_priors}"
python_bin="${PYTHON:-python}"
tasks=(AS2Maneuver AS2ForwardJump AS2Backflip G1Maneuver G1JumpTurn G1JumpTurn90 G1JumpTurn270 G1FrontFlip G1RightFlip)
for task in "${tasks[@]}"; do
    "$python_bin" scripts/maneuver/collect.py "$task" --out "$output_dir" "${@:2}"
done
"$python_bin" scripts/maneuver/relabel.py --dir "$output_dir"
for task in "${tasks[@]}"; do
    for variant in '' Sparse Shaped; do
        "$python_bin" scripts/maneuver/verify.py "$task$variant" --dir "$output_dir"
    done
done
