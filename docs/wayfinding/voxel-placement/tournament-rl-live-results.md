# Tournament RL, live run (arm T-A) - final scoring and what it shows

*Written 2026-12-07. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Pre-registration: `tournament-rl-run-preregistration.md` (Amendment 3). The run is a repeat of the T-A run described in
`tournament-rl-run-results.md`, with the render engine's step log switched on. Final scoring was run once, on the final checkpoint, with no checkpoint selection.*

## Short answer

The trained policy builds closer-to-real buildings than P1 on 300 footprints it never saw (**W1 passes**), but it does so by **collapsing to one building per footprint** (**W3b fails**: its 16 samples on
one footprint differ by 0.067 on average, against 0.477 among real similar buildings). The registered T0 gate failed by 0.008 and was **waived by the owner**; the waiver is recorded, the number is not changed.
Under the registered verdict order the label is **WINS ONLY AS WELL AS A BOX**. The owner asked to set the box aside for now, and read that way the finding is **a win by collapse (W3b)**.
W2 was scored afterwards (see below) and passes, so every gate except the box (W1b) and diversity (W3b) passes.

## What ran

Same configuration as the earlier T-A run: start policy P1, closeness reward R (best 16^3 IoU against the 50 aligned train buildings of similar footprint), 4 train footprints x 16 agents plus 3 watch
footprints x 6 agents per generation, PPO clip 0.2, lr 3e-5, group-relative advantage, beta 0, seed 0. It differs from the earlier run only by `--steplog` in place of `--live`.
Generations 0 to 26 ran in 28,833 s and stopped at the 8-hour wall-clock cap (the registration expected about 48 iterations; the run reached 27).
Commands (kept here because the scripts live outside git, in `vp_data`):

```
# training: vp_data/tournament_rl/TA_live/run.sh
python scripts/voxel_placement/tournament_rl.py --data vp_data/pilot --policy vp_data/policy/model.pt --out vp_data/tournament_rl/TA_live \
    --steplog vp_data/tournament_rl/TA_live/steps.ndjson --beta 0 --adv group
# final generation: vp_data/tournament_rl/final/gen.sh (300 generator-test footprints, pool 512, area rule, one draw at T = 1)
python scripts/voxel_placement/generate.py --data vp_data/pilot --model vp_data/runs/A/model.pt --policy vp_data/tournament_rl/TA_live/model.pt --n 1 --rule area --name TA --out vp_data/tournament_rl/final
# diversity samples: 60 footprints (seed 5) x 16 samples, four shards
python scripts/voxel_placement/analyze_tournament_rl.py sample --data vp_data/pilot --model vp_data/runs/A/model.pt --policy vp_data/tournament_rl/TA_live/model.pt --out vp_data/tournament_rl/final --shard i/4
# scoring
python scripts/voxel_placement/analyze_tournament_rl.py score --data vp_data/pilot --pol vp_data/pol --ta vp_data/tournament_rl/final --train-log vp_data/tournament_rl/TA_live/train_log.jsonl --out vp_data/tournament_rl/final/result.json --waive-t0
```

Files copied beside this note: `tournament-run/live/result.json`, `tournament-run/live/train_log.jsonl`, and three renders in `renders/tournament_live_samples_*.png` (PNGs are gitignored in this repo, so these are local copies; the originals are in `vp_data/tournament_rl/final/renders/samples_<footprint>.png`, made by `render_samples.py`).

## Gates

| Gate | Value | Needs | Result |
|---|---|---|---|
| T0 (it learned): mean group R of the last 5 generations | 0.799 | at least 0.807 (P1 baseline 0.787 + 0.02) | **FAIL by 0.008, waived by the owner** |
| W1 (beats P1): median paired R gap on 300 footprints | +0.069 (0.848 against 0.765) | at least 0.02, one-sided Wilcoxon p below 0.0167 | **pass**, p = 5e-39 |
| W1b (beats the extruded box) | -0.016 (0.848 against 0.872) | at least 0.02 | fail (set aside by the owner for now) |
| W3a near-copy share (IoU 0.90 or more to any train building) | 0.33 | at most real share 0.377 + 0.15 | pass |
| **W3b within-footprint diversity** (60 footprints x 16 samples) | **0.067** | at least half the target-set diversity 0.477, i.e. 0.238 | **FAIL** |
| W3c median R not above par (real 0.856) | 0.848 | at most 0.906 | pass |
| Median footprint coverage | 1.00 | at least 0.80 | pass |
| W2 S1 height KS rise against P1 | -0.173 (KS 0.253 to 0.080) | at most 0.20 | pass |
| W2 S7 ground-contact KS rise against P1 | +0.077 (0.050 to 0.127) | at most 0.20 | pass |
| W2 validator score per placement | 2.21 (P1 2.71) | at most 2x real 3.86 = 7.73 | pass |

Registered verdict order (Amendment 1 D) checks W1b before W3, so the printed label is WINS ONLY AS WELL AS A BOX, and W3b is listed separately in the scorer's findings.

## W2, scored afterwards

The registration left W2 unscored because it assumed the frozen validator pipeline was out of reach; the existing mitigation statistics and the per-placement validator scores stored by `generate.py` are enough, so it was run
afterwards with `analyze_tournament_rl.py w2` (output `tournament-run/live/w2.json`). Median height is 8 cells, the same as real buildings (P1 10), and the height variance falls from 1.62 to 0.23: flat tops.
S5 (share of blocks of 16 cells or more) moves away from real (KS 0.24 to 0.51), which fits the shrinking block size; it is not a gate. W2 passing says the height and ground-contact exploit of the earlier validator
route did not come back. It does not say the buildings are varied.

## What the numbers say

- **Real improvement on held-out footprints.** Median R rises from P1's 0.765 to 0.848, within 0.007 of real buildings (0.856). This is the strongest number here: 300 unseen footprints, paired test.
- **It is the same building every time.** Mean pairwise difference between the 16 samples is 0.067 over the 60 diversity footprints. The three rendered footprints were drawn at random, not chosen by outcome:
  0.008 (footprint 2107), 0.082 (1150), 0.121 (1468). The renders show solid flat-topped volumes filling the footprint, differing only by a few loose roof blocks. No wings, setbacks or courtyards appear.
  This is the registered expectation (a reward maximised by the most typical building) and not a bug.
- **Completion fell.** 81% of trained buildings reach the volume budget, against 95% for P1. On footprint 1468 all 16 samples used the 800-block step limit (the real building has 372 blocks) without reaching the
  budget, because the policy places mostly 1-cell blocks.
- **Near-copies rose from 11% (P1) to 33%.** That passes W3a only because real buildings are themselves 38% near-copies of the corpus.
- **Training curves.** Watch R (3 fixed footprints, no gradient) rises from 0.743 to 0.840 and flattens after about generation 10. Train-group R is noisy (0.61 to 0.90) because footprints and budgets change every generation.
  KL to P1 grows to 0.32 and was still growing at the cap.

## Reconciliation with the earlier run

The earlier note says the reward did not rise on the training footprints and that the held-out watch rise "does not show learning" because the P1 level was not logged. The two runs agree:

| | earlier run | this run |
|---|---|---|
| iteration -1 mean group R (P1) | 0.7868 | 0.7868 (identical) |
| iteration 0 watch R / group R | 0.743 / 0.729 | 0.743 / 0.729 (identical) |
| watch R at generation 25 | 0.830 | 0.837 |
| T0 last-5 mean group R | 0.784 (fail by 0.023) | 0.799 (fail by 0.008) |
| KL to P1 at generation 25 | 0.27 | 0.22 |

The runs match to the digit at the start and then diverge through GPU non-determinism. Both fail T0, and both show the watch rise. What is new is the held-out scoring, which is what shows the rise is real
(W1) and that it comes with a collapse (W3b). The earlier checkpoint (`vp_data/tournament_rl/TA/model.pt`) has not been scored; scoring it would be a replicate.

## Limits

One seed per run, two runs, one arm, 27 generations. The three watch footprints and the three rendered footprints cannot carry a claim on their own; the 300-footprint and 60-footprint numbers can.
R compares shapes with the train corpus and says nothing about whether a person would accept the building; no human rated any output. The T0 gate was waived by the owner, not passed.

## Process deviations

- W2 was scored after the main scoring, from stored generations, with the registered thresholds (the S1 and S7 rises and score limit of the earlier RL analysis, plus the coverage floor).
- The final scorer `analyze_tournament_rl.py` did not exist when the run finished. The pre-registration said it would be written during training and committed before any scoring. It was written after training, before the
  scoring was run, and committed afterwards. Its gate thresholds are the ones in the pre-registration (T0 +0.02, W1 +0.02 and p below 0.0167, W3a +0.15, W3b 0.5, W3c +0.05, coverage 0.80).
- T0 was waived by the owner after it failed, in conversation, on 2026-12-07.
- The diversity samples use their own random streams (seeded by seed 5, footprint and sample index), so the 300-footprint generation and the 960 diversity samples are independent draws.
