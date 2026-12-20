# G1 open-loop parkour priors

Use the complete wall flips and the vault clearance prefixes first. The wall flip prefixes offer extra touchdown examples. Four start IDs overlap with complete flips, so deduplicate by world ID within each task if mixing both sets.

## Held-out evaluation

Each row uses 512 stationary starts at 50 Hz with matched initial checkpoints (seed 94351). One fixed action sequence per motion runs without feedback or intermediate resets. Baselines are the repaired [multiple shooting](MULTIPLE_SHOOTING.md) sequences derived from LocoTO.

| Motion | Plant | Clearance or inversion | Touchdown | Upright finish |
|---|---:|---:|---:|---:|
| Vault baseline | 344 | 17 | 1 | 0 |
| Vault optimized | 359 | 169 | 34 | 0 |
| Wall flip baseline | 475 | 33 | 19 | 1 |
| Wall flip optimized | 512 | 402 | 393 | 59 |

Plant requires obstacle force above 5 N on two control steps at the right wrist for vault or left ankle for wall flip. Vault clearance requires the pelvis beyond the box, both ankle centers over 14 cm beyond it, no prior foot strike on the box, pelvis height above 45 cm, absolute lateral offset below 85 cm and upright cosine above 0.3. Wall inversion requires cosine below −0.7 and pelvis height above 75 cm after planting. Touchdown requires a loaded foot on the ground, cosine above 0.7 and height above 35 cm after the milestone, with clearance maintained at vault touchdown. Finish additionally requires floor contact, height above 60 cm and cosine above 0.85 for the last five frames. This tests 0.1 seconds of final posture. Exact rotation and longer balance remain unverified.

## Replay the saved commands

Run from newrl-mpc with the sibling NewRL environment (Warp 1.19). Select an idle GPU. Inputs in outputs/shooting are local ignored files including refs, final and repair3.

```bash
export CUDA_VISIBLE_DEVICES=0
py=../../newrl/.venv/bin/python
script=scripts/maneuver/direct/robust_parkour.py
check=$(mktemp -d outputs/shooting/check.XXXXXX)
"$py" "$script" vault --source repair3 --replay outputs/shooting/robust/vault/actions.npz --out "$check" --seed 94351 --collect
"$py" "$script" wallflip --source final --replay outputs/shooting/robust/wallflip/actions.npz --out "$check" --seed 94351 --collect
```

The collector runs again and keeps up to 32 worlds per archive at a common endpoint. It restores every decision checkpoint in reverse world order and compares one-step observations, rewards and flags through the selected span (absolute and relative tolerance 0.002). GPU contact differences can change results across layouts. Serialization is checked exactly against the source rows.

Under outputs/shooting/robust, vault/prefix.pt contains 32 × 116 steps through clearance. wallflip/prefix.pt contains 32 × 119 through touchdown and wallflip/complete.pt contains 32 × 152 through the horizon. Read with ReplayBuffer.from_rollout. See archives.json for selected IDs and collection.npz for the collection trace. Prefix ends retain the true nonterminal successor. Use the obstacle and sensor configuration in setup and relabel for the target RLPD task before training. The stored rewards come from G1Maneuver. No policy training has been evaluated.

## Repeat the search

Use the shell variables above. Deterministic coordinate search tests smooth joint pulses on 4096 worlds with 32 matched starts per candidate, then 64 for recovery. Reset groups change every 12 iterations. The current script freezes all commands before the branch at step 60, a correction made after the original search. Use the frozen replay commands above to evaluate the exact saved actions.

```bash
run=$(mktemp -d outputs/shooting/search.XXXXXX)
"$py" "$script" vault --source repair3 --rounds 84 --train-seed 943 --out "$run/stage1"
"$py" "$script" wallflip --source final --rounds 72 --train-seed 943 --out "$run/stage1"
"$py" "$script" vault --source repair3 --warm "$run/stage1/vault/actions.npz" --rounds 72 --train-seed 28703 --out "$run/stage2"
"$py" "$script" wallflip --source final --warm "$run/stage1/wallflip/actions.npz" --rounds 72 --train-seed 28703 --out "$run/stage2"
```

Stage 1 and 2 search times were 54.26 and 47.79 seconds for vault, 51.80 and 50.99 seconds for wall flip. They exclude initial shooting, setup, evaluation and export. Stage logs and development metrics (seed 21709) live under robust/stage1 and robust/stage2. In replay mode the seconds field measures action loading, validation and saving only.
