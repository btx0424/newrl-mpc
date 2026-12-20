# G1 multiple shooting experiment

Run from newrl-mpc on a free GPU. The measured environment is the sibling NewRL checkout with Warp 1.19. The project environment has a different Warp version. The local ignored directory outputs/shooting/refs contains LocoTO parkour clips and compact raw PD seeds from the original benchmark. The clips came from unmodified LocoTO 2f270a5ec10d5c987c598e078f1f95a2e0d15298. Save new experiments to a fresh directory.

```bash
py=../../newrl/.venv/bin/python
script=scripts/maneuver/direct/multiple_shooting.py
"$py" scripts/maneuver/direct/test_multiple_shooting.py
out=$(mktemp -d outputs/shooting/run.XXXXXX)
for task in G1JumpTurn90 G1RightFlip vault wallflip; do
    "$py" "$script" "$task" --out "$out" --steps 24 --lookahead 22 --lift .04
done
```

Replay the frozen commands measured in the final run without intermediate feedback or resets.

```bash
check=$(mktemp -d outputs/shooting/check.XXXXXX)
for task in G1JumpTurn90 G1RightFlip vault wallflip; do
    stage=shooting
    case "$task" in vault|wallflip) stage=repaired ;; esac
    "$py" "$script" "$task" --replay "outputs/shooting/final/$task/$stage.npz" --out "$check" --seed 90647
done
```

## Method

The optimizer uses batched central differences on NewRL stateless rollouts. Each block optimizes the initial joint coordinates, velocities and all motor commands. The first state stays fixed. Quaternion signs follow the reference and quaternions are normalized. The backward pass eliminates block controls and continuity slacks. A dynamic program chooses line-search steps jointly across the chain. Soft continuity weights rise from 2 to 250. Solver buffers start from reset at segment boundaries. Residual discontinuities remain, especially around contacts. The last partial block holds its last action through padding only during optimization.

The turn and right flip track the nominal replay of existing seeds. To test repair, leg commands are scaled by 0.52 on steps 35 through 52 for the turn and by 0.96 on steps 22 through 37 for the flip. These trials measure recovery with a known reference. Parkour starts with a direct PD conversion. Two-step blocks worked better around impacts than the initial five-step blocks. Parkour additionally uses a deterministic grid of feedback gains during offline projection and a rolling Gauss–Newton repair from step 54. The lift argument adds a sinusoidal vertical tracking offset at steps 80 through 117 during repair. All scored commands are fixed before rollout.

## Results

The final and validation folders store the measured run and replay on a separate reset seed. Times cover setup, optimization and evaluation from cached references, excluding Python imports. Each task ran on one RTX 5090. Small floating-point changes can alter line-search decisions and final success rates.

| Task | Seed 0 after repair | Seed 90647 | Total seconds |
|---|---:|---:|---:|
| G1JumpTurn90 | 474/512 | 483/512 | 14.88 |
| G1RightFlip | 209/512 | 218/512 | 13.59 |
| Vault | 0/512 | 0/512 | 57.46 |
| Wall flip | 1/512 | 0/512 | 61.88 |

The two registered tasks use the terminal task reward. Parkour uses a diagnostic screen requiring at least two steps above 5 N on the designated obstacle contact during steps 80 through 111, foot loading and an upright pelvis above 0.6 m for the final five steps. The vault must finish past the box. The wall flip must invert above 0.75 m. This screen does not certify exact choreography or long-term stability. The saved contact traces and pelvis paths allow independent inspection. No parkour seed passed the 10% target or was installed for training.
