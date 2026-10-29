# Prefix ablation of the validator pilot - results

*2026-10-29. Pre-registration `prefix-ablation-preregistration.md` (committed `2931586` before any ablated model).
Raw: `contact-ablation/P0_*.json`, `P1_*.json`. Same eval (37,114 prefixes), arm A loss, seed 0, retrained.*

| arm | M1 AUC | M2 | M3 top-1 of 8 | gain kept over B0 |
|---|---|---|---|---|
| full model (pilot) | 0.8225 | 0.810 | 0.422 | 100% |
| X2 neighbours removed (previous ablation) | 0.7995 | 0.785 | 0.397 | 85% |
| **P1 height profile only** (no block list) | **0.7889** | 0.777 | 0.385 | **79%** |
| **P0 no prefix** (footprint + candidate only) | **0.7327** | 0.734 | 0.336 | **43%** |
| B1 (CPU, context features) | 0.751 | | 0.359 | |
| B0 (CPU, candidate features) | 0.665 | | | 0% |

## Reading (pre-registered rules): MIXED

- Footprint + candidate carry it? P0 keeps 43%, below the 85% bar: **no**.
- Height profile carries it? Needs P0 < 75% (met) and P1 >= 85% (P1 is 79%): **not met**.
- Layout matters? Needs P1 < 75% (P1 is 79%): **not met**.
- P1 sits between the bars, so the pre-registered answer is mixed.

## What the steps say (descriptive; one seed, differences above about 0.01 are real)

| step | AUC gain |
|---|---|
| B0 candidate-only features to P0 footprint (full 64x64 shape) + candidate | +0.068 |
| P0 to P1: add the prefix's height profile | +0.056 |
| P1 to X2: add the block layout away from the candidate | +0.011 |
| X2 to full: add the candidate's immediate neighbours | +0.023 |

- The footprint shape and the candidate alone already give 0.733, above B0's 0.665 and about B1's level of 0.751
  minus 0.018. So the model's score is about a third footprint and candidate.
- Knowing roughly where and how high the prefix stands adds a further 0.056 and gets to 0.789, which is 96% of the
  way from P0 to X2 and 79% of the full model's gain.
- The detailed arrangement of placed blocks and their immediate neighbours account for the last 0.034
  (0.789 to 0.8225).
- So the signal is mostly coarse: footprint, candidate, and the prefix's overall extent and height. It is not
  mostly fine layout or local contact.

## Limits

- A height map still shows where the prefix is, so P1 leaks some layout; the 0.034 is a floor on what layout adds.
- P0 has no progress information at all (B0 has the progress fraction). The comparison B0 vs P0 is therefore not like
  for like; the steps table is a decomposition of the model's behaviour, not of B0.
- One seed per arm; steps are sequential and may not add up under other orderings of the ablations.
- Real-vs-swap remains a proxy and human agreement is unmeasured.

## What it means for the generator and the route

A generator rewarded by this validator would be rewarded mostly for coarse things: placing candidates where and at
heights real buildings' pieces sit given the footprint and how tall the build already is. That is a weak notion of
"can still become a building", and an easy target to satisfy without making a coherent building. Combined with the
all-yes human round and the failed corpus lookup, the validator is a scorer of plausible placement statistics, not
yet shown to be a judge of validity. #192's reward-hacking audit remains necessary.
