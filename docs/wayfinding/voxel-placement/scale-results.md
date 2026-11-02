# Data scale-up - results

*Scored 2026-11-02 against `scale-preregistration.md` (commit f077190, change log updated after the code review).
Raw numbers: `scale/analysis.json`, `scale/validator_v2_result.json`, `scale/policy_v2_result.json`.
Scripts: `analyze_scale.py`, `build_dataset.py --scheme v2`.*

## Verdict: SCALE DOES NOT HELP

More data (229,296 train buildings, 9.6x the pilot, all three original sources plus up to 20,000 per BuildingWorld city)
at the same compute did not change the validator, the imitation policy, or the exploit.

## D0: the scale-up worked mechanically (passed)

| | v1 (24,000 buildings) | v2 (229,296 buildings) | bar |
|---|---|---|---|
| validator held-out AUC | 0.8222 | 0.8254 | >= 0.80 |
| validator paired accuracy | 0.8102 | 0.8130 | |
| validator top-1 of 8 | 0.4222 | 0.4308 | |
| P1 top-5 accuracy | 0.2354 | 0.2217 | |
| P1 top-5 ratio to random | 4.02 | 3.79 | >= 3 |

Training steps are equal (17,100 and 34,518). The validator gained 0.003 AUC and P1 lost 0.014 top-5: both inside what
a second seed could move.

## D1: the exploit shrinks (failed) and D2: partial improvement (failed)

Generator test on the same 300 footprints, area rule, volume matched to real; real placements scored by V2 give 3.22
per placement (v1: 3.86).

| arm | S1 KS | S7 KS | median KS (S1 to S8) | median height (real 8) | median coverage (real 1.0) | score per placement | blocks |
|---|---|---|---|---|---|---|---|
| v1 N=1 | 0.25 | 0.05 | 0.24 | 10 | 1.00 | 2.71 | 335 |
| v1 N=8 | 0.89 | 0.65 | 0.62 | 16 | 0.52 | 13.67 | 212 |
| v1 N=64 | 0.99 | 0.75 | 0.59 | 16 | 0.49 | 15.12 | 181 |
| v1 N=512 | 1.00 | 0.77 | 0.61 | 16 | 0.48 | 15.34 | 177 |
| v2 N=1 | 0.21 | 0.07 | 0.27 | 10 | 1.00 | 2.04 | 344 |
| v2 N=8 | 0.88 | 0.67 | 0.60 | 16 | 0.53 | 11.55 | 222 |
| v2 N=64 | 0.99 | 0.74 | 0.61 | 16 | 0.51 | 11.97 | 175 |
| v2 N=512 | 1.00 | 0.77 | 0.62 | 16 | 0.50 | 12.09 | 166 |

- **D1:** at N=512 against N=1, the S1 KS rise is 0.79 and the S7 KS rise is 0.70 (limit 0.20 each). The score per
  placement is 12.09, against a limit of 6.45 (2x the real 3.22). Failed on all three.
- **D2:** the v1 rises were 0.74 and 0.72, so the v2 improvements are -0.04 and +0.01 (bar 0.25). Failed.
- The classifier audit AUC is 0.91 for v2 N=1 and 0.99 to 1.00 for the searched arms, as in v1.
- Legality: 56,752 generated blocks replayed (60 buildings per arm), 0 illegal.

## What this says and does not say

- The exploit is unchanged: best-of-8 is enough to push buildings to the height ceiling and use half the footprint, in
  both v1 and v2. The relative score inflation is 3.75x real in v2 against 3.97x in v1.
- At equal compute, 9.6x the data (including all three original places) neither improved the validator's held-out
  validity nor changed how it can be searched. A small-data explanation for the exploit is therefore not supported at this
  compute and architecture.
- It does not show that no amount of data or compute would help. Not tested: training to convergence on all the data,
  a larger model, a different loss, adversarial negatives, ensembles, or any change in what the validator is asked.
- One seed per model. Differences under about 0.1 KS are inside seed noise; the headline gaps (0.79, 0.70) are far
  outside it.
- No human judgement was used.

## Stop

Work stops here for the owner. Not started: RL at scale, the pairwise-preference reward model, resuming the consensus
step (its teachers are v1 models).
