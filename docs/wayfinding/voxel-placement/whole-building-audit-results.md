# Whole-building human audit - results

*Rated 2026-11-01 by the owner, one rater, run once. Pre-registration: `whole-building-audit-preregistration.md`
(ef193fb). Answers, key and scored result: `whole-building-audit/`.*

## Verdict: HUMANS ACCEPT SEARCHED BUILDINGS

The instrument check passed, narrowly, and the pre-registered reading is that the owner accepted the validator-searched
buildings about as often as the unsearched ones.

| arm | could be real | not real | unsure | share yes (95% CI) |
|---|---|---|---|---|
| real | 20 | 0 | 0 | 1.00 (1.00 to 1.00) |
| P1 (policy, no search) | 18 | 2 | 0 | 0.90 (0.75 to 1.00) |
| P512 (policy + validator, N=512) | 19 | 1 | 0 | 0.95 (0.85 to 1.00) |
| R0 (random proposals, control) | 10 | 9 | 1 | 0.53 (0.30 to 0.74) |

- **Instrument check:** A(real) 1.00 >= 0.70, and A(R0) 0.53 <= 1.00 - 0.30 = 0.70. Passed, but the control was judged
  plausible about half the time, so the instrument separates only the roughest arm.
- **Gate:** A(P512) 0.95 >= A(P1) - 0.10 = 0.80, so HUMANS ACCEPT SEARCHED BUILDINGS.
- **Best of four** (18 footprints with a pick, 2 "can't pick"): P512 7, real 5, P1 3, R0 3.
- **Validator agreement:** the owner's pick was also the highest validator-scored building on 7 of 18 footprints
  (0.39, chance 0.25). The validator's AUC for the owner's yes against no, pooled over P1 and P512, is 0.58 on only 3 "no"
  answers, which carries almost no information.

## What it means

- **The exploit shows up in statistics, not to this rater's eye.** Searched buildings reach the grid ceiling, cover about
  half the footprint and score 4x real, yet were accepted 19 times in 20, and picked as best more often than the real
  building (7 against 5, inside the noise).
- **So "REWARD EXPLOITED" (policy step) is a verdict about statistical similarity to real data**, not about what a person
  rejects at this unit. Both are true at once. Which one matters depends on what the buildings are for.
- **This does not show the validator tracks human taste.** Nearly everything was accepted (4 "no" among the 60 generated
  real-like buildings), the same pattern as audit round 1. With that few rejections the audit has little power to
  measure agreement. The best-pick agreement (7/18) is suggestive and weak.
- **The policy-only buildings are good enough to pass:** 90% accepted, against 100% for real.

## Limits

- 20 footprints, one rater, wide intervals. The 0.05 gap between P512 and P1 is far inside them.
- The instrument check passed narrowly. A control accepted 53% of the time means the rater is lenient, and a subtle
  defect would not show.
- Footprints are random draws, many of them tall and narrow, where a tall building is plausible whatever the arm.
- Two fixed views and blocky 4-voxel cells. An inner void or a back-side defect could be hidden.
- The rater knows the project. Each arm shares volume and footprint, so differences shown here are about shape only.
- This tests whether a person sees the exploit, not how a trained agent would behave.

## Stop

Per the pre-registered stop rule, work stops here for the owner.
