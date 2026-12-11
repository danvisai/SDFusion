# Best-of-N under the learned preference reward - results

*2026-11-03. Scored exactly as in `preference-search-preregistration.md` (commit ab8ff0a, written before generation). Agent-run,
one seed, v1 models, no human judgement, not owner-signed.*

## Verdict: REWARD HOLDS UNDER SEARCH (F0, F1, F2 pass), with a built-in circularity

261 unseen footprints (the 300 generator-test footprints minus the footprints used for the reward labels (the two audits
shared one footprint, so 39 cards cover 38 footprints), 64 complete P1 buildings sampled for each, a picker chooses among the first N. Real volume budget, area rule.

| picker | N | S1 height KS | S7 ground-contact KS | median height (real 8) | median footprint covered | validator score per placement |
|---|---|---|---|---|---|---|
| random | 1 | 0.23 | 0.06 | 11 | 1.00 | 2.68 |
| reward | 8 | 0.07 | 0.06 | 8 | 1.00 | 3.56 |
| reward | 64 | 0.07 | 0.08 | 8 | 1.00 | 4.98 |
| validator | 8 | 0.42 | 0.08 | 13 | 0.96 | 5.22 |
| validator | 64 | 0.49 | 0.13 | 14 | 0.93 | 7.34 |

- **F0 (control sane):** random N = 1 has S1 KS 0.23, S7 KS 0.06, coverage 1.00. Pass.
- **F1 (reward resists search):** reward-picked S1 KS goes from 0.23 (N = 1) to 0.07 (N = 64), S7 KS from 0.06 to 0.08, coverage 1.00. Pass.
- **F2 (better than the validator):** at N = 64 the validator picker's S1 KS is 0.49, the reward picker's 0.07, a gap of 0.42 against a bar of 0.25. Pass.

## How to read it

- The learned reward, used as a picker over whole buildings, moves the pool toward real height (median 8, equal to real) where the validator
  moves it away (14). Picking by validator score reproduces the known exploit in this setting too, though milder than per-step search: height KS 0.49 at N = 64, coverage 0.93.
- **Circularity, stated in the pre-registration:** the reward is a linear function of S1 to S8 and the gates are measured on S1 to S8. Its fitted weights
  penalise height (-0.66) and reward ground contact (+0.69), so a picker that lowers S1 KS is partly what the reward was built to do.
  This passes a test of the reward's mechanics. It does not show people prefer the picked buildings.
- The candidates all come from P1, a whole-building picker over 64 samples, not per-step search. The scale-up exploit came from per-step search, which the
  reward cannot be applied to directly (it scores finished buildings). Whether it survives as an RL reward is untested.
- The reward is trained on 134 pairs with a lenient rater and a weak held-out accuracy (0.63). That it also pulls toward real statistics is
  consistent with that signal, not proof of it.

## Limits

One seed, one reward fit, 261 footprints. No human audit of the N = 64 picks. A 9-feature linear reward. Whole-building picking only.

Files: `preference/search_result.json`.
