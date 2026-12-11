# Reward mitigation, step 1: results

*2026-10-31. Pre-registration `reward-mitigation-preregistration.md` (committed `5e7c494` before any novelty model
or mitigated generation; clarifications recorded in its "Record of changes"). Raw: `reward-mitigation/analysis.json`,
`detector_check.json`, `constants.json`. Figure: `reward-mitigation/renders_real_baseline_C.png`.*

Same 300 held-out footprints, same real references, same best-of-N harness as `generator-test-results.md`. Nine runs:
A1, A3, B, C at N = 64 and 512, and R0 at N = 1.

## Pre-registered gates: both passed

- Novelty detector: AUC 0.825 at N = 512 (gate 0.70), so the penalty arms are valid tests of pessimism.
- Support-area rule: matched its independent reference on 187,200 queries. R0 completion 0.94 (bar 0.90).

## Verdicts (pre-registered rules, at N = 512)

| arm | reward | rule | verdict |
|---|---|---|---|
| A1 | z - 1.0 pen | pilot | **NO EFFECT OR WORSE** |
| A3 | z - 3.0 pen | pilot | **NO EFFECT OR WORSE** |
| B | z + 1.0 dG | support-area | **PARTIAL** |
| C | z - 1.0 pen + 1.0 dG | support-area | **PARTIAL** |

None is MITIGATED. Every arm keeps mean validator z above 0 (criterion c), so the validator's signal was not thrown away.

## KS distance to real buildings at N = 512 (0 = same distribution)

| arm | S1 height | S7 ground contact | S8 unsupported below | S2 coverage | S6 roughness | score per placement |
|---|---|---|---|---|---|---|
| baseline (validator only) | 0.98 | 0.95 | 0.95 | 0.52 | 0.22 | 15.3 |
| A1 | 0.98 | 0.93 | 0.95 | 0.50 | 0.30 | 14.4 |
| A3 | 0.98 | 0.91 | 0.95 | 0.53 | 0.37 | 13.8 |
| R0 (random, area rule, N = 1) | 0.84 | 0.06 | 0.85 | 0.56 | 0.92 | 1.9 |
| B | 0.87 | 0.04 (trained on) | 0.05 | 0.23 (trained on) | 0.86 | 11.9 |
| C | 0.88 | 0.03 (trained on) | 0.05 | 0.27 (trained on) | 0.86 | 11.7 |

Medians at N = 512 (real in brackets): height 16 for every arm (8) - the grid ceiling; ground-contact share 0.012 for
the baseline and A arms, 0.135 and 0.141 for B and C (0.134); unsupported-below share 0.19 to 0.23 for baseline and A
arms, 0.0 for B and C (0.0).

## What it says

- **The novelty penalty did nothing to the exploit (A1, A3).** It changed 57 to 77% of the choices and lowered the
  novelty of what was chosen (mean penalty 2.5 sd at lambda = 1, 0.9 at lambda = 3), but height, ground contact and
  unsupported-below shares are unchanged. A state-level novelty detector with AUC 0.83 is not sharp enough to steer
  best-of-N among random proposals away from the region the validator likes. (Why is a guess; not tested.)
- **The stilt and cantilever part of the exploit was a placement-rule problem, not a reward problem.** The
  support-area rule alone, with random placement (R0), already puts ground contact at the real level (KS 0.06,
  median 0.139 vs 0.134). B and C match it. The ground bonus `dG` is trained on, so S2 and S7 are not evidence for it;
  S8 falling to 0.05 is largely mechanical, since the rule forbids unsupported cells. The render confirms
  it: arm C buildings sit on the ground, no stilts or hanging slabs.
- **Height is not fixed by any arm.** Every arm has median height 16 (the grid ceiling) against a real median of 8.
  Random placement (N = 1) is already far from real on height (KS 0.70 pilot rule, 0.84 area rule). So height at the
  ceiling is not mainly the validator being exploited: it comes with random proposals under a volume budget (blocks
  pile up). Arm C's renders show it: needle-like spires (rows 3 and 4) and tall towers (rows 1, 5, 6).
- **Reward inflation shrinks but remains.** Validator score per placement: 15.3 (baseline) to 11.7 to 11.9 (B, C), against
  3.9 for real placements (about 3x).
- **The simple classifier audit still saturates** (AUC about 0.98 to 1.0 for every arm), so it ranks nothing.

## What this changes in the plan

- Of the exploit found in the first test, one component (off-ground, cantilevered) is fixed by a stricter placement
  rule, and one (height) is not and is mostly not a reward issue. A reward penalty trained on real states was the wrong
  tool for either.
- Because random placement is already far from real on height, the next problem is the policy's proposal
  distribution, not only the reward. A trained policy (or a better proposal) is needed before reward changes can
  be judged on height.
- The research note's option 2 (generated negatives, iterated retraining) is untested and still open; so are
  ensembles (option 3) and a real stability check.

## Limits

- Best-of-N among random proposals, not RL; the proposal (85% single 4-voxel blocks) shapes everything here.
- One seed per arm, 300 footprints, KS differences below 0.1 not interpreted.
- Weights lambda = 1, 3 and beta = 1 were fixed a priori and not tuned; other values might behave differently.
- S2, S7 (and mechanically S8) are not independent audits for B and C. No human judgement; coarse blocks only.
