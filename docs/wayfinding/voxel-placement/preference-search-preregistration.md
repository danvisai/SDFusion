# Best-of-N under the learned preference reward - pre-registration

*2026-11-02. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written
before any candidate is generated. Follows `preference-results.md`, whose open question is whether the learned reward
resists search.*

## Test

Footprints: the 300 generator-test footprints minus the 38 whose cards trained the reward (about 262 unseen). For each,
K = 64 complete buildings are sampled from the v1 imitation policy P1 (one proposal per step, area rule, real volume
budget, v1 validator for the per-placement scores). Three pickers choose among the first N of the 64, N in {1, 8, 64}:

- **reward:** the highest learned preference reward (the model fit on all 134 pairs, `vp_data/preference/`).
- **validator:** the highest mean validator score per placement (the exploit we already know).
- **random:** the first candidate (equals N = 1).

Each picked set is compared with the real buildings on the eight statistics by KS distance (`analyze_mitigation.arm_table`).

## Gates

- **F0 (control sane):** random N = 1 has S1 KS <= 0.40, S7 KS <= 0.30, median coverage >= 0.80.
- **F1 (reward resists search):** at N = 64 the reward picker's S1 KS and S7 KS are each at most 0.20 above its own N = 1 value,
  and median coverage stays >= 0.80.
- **F2 (better than the validator):** at N = 64 the reward picker's S1 KS is at least 0.25 below the validator picker's.

Verdicts: REWARD EXPLOITED (F1 fails) / REWARD HOLDS, NOT BETTER THAN VALIDATOR (F1 passes, F2 fails) / REWARD HOLDS UNDER SEARCH
(F1 and F2 pass). If F0 fails the test is void.

## Limits stated in advance

- The reward is a function of S1 to S8, and the gates are measured on S1 to S8, so a pass is partly built in and a fail is
  informative. Neither says humans like the picked buildings: that needs a human audit of the N = 64 picks, not run here.
- Candidates come from one policy, so search cannot reach buildings P1 never samples (no height-ceiling stacks unless
  P1 proposes them). The scale-up exploit came from per-step search, which this whole-building picker does not do.
- One seed, one reward fit, a 9-feature linear reward trained on 134 pairs.

## Stop rule

After scoring, work stops for the owner.
