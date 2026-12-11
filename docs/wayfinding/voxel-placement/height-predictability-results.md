# Is building shape predictable from footprint and budget? - results

*2026-11-17. Pre-registration: `height-predictability-preregistration.md` (not yet committed). Numbers: `vp_data/height_reg/result.json` and `<arm>_s<seed>.json` (training logs).
Code: `scripts/voxel_placement/height_regressor.py` (10 tests in `test_height_regressor.py` pass, with `test_closeness.py` 25 of 25). Agent-run; 2,335 test buildings; 3 seeds per arm; no human judgement.*

## Verdict as pre-registered: PREDICTABLE (narrowly, and the effect is small)

Paired against the extruded box on the 2,335 eval buildings with pieces (1,447 non-prism, 888 prism). Means with a 10,000-resample bootstrap over buildings. All values are per seed.

| gate | limit | R24 (24k train) s0 / s1 / s2 | R229 (229k train) s0 / s1 / s2 |
|---|---|---|---|
| I1 height error, all buildings (E_box - E_model, cells) | >= 0.05, CI > 0 | 0.063 / 0.060 / 0.061, pass | 0.073 / 0.073 / 0.072, pass |
| I2 height error, non-prism | >= 0.10, CI > 0 | 0.106 / 0.101 / 0.104, pass | 0.121 / 0.121 / 0.120, pass |
| I3 own-building IoU, all (model - box) | >= 0.01, CI > 0 | 0.0103 / **0.0099** / 0.0101, seed 1 **fails** | 0.0117 / 0.0119 / 0.0116, pass |
| passes all three | | 2 of 3 seeds | 3 of 3 seeds |

R24 passes by the registered majority rule (2 of 3 seeds), so the verdict is **PREDICTABLE**. Seed 1 misses I3 by 0.0001. Every gate was cleared by a small margin (I2 by 0.001 to 0.006).

## How big the effect is

| | E all | E non-prism | E on the 192 | own-IoU all |
|---|---|---|---|---|
| box | 0.417 | 0.673 | 0.661 | 0.927 |
| NN-profile (50 aligned neighbours, budget-scaled) | 0.448 | 0.635 | 0.634 | 0.925 |
| R24 regressor | 0.354 to 0.357 | 0.567 to 0.572 | 0.555 to 0.559 | 0.937 |
| R229 regressor | 0.344 to 0.345 | 0.552 to 0.553 | 0.542 to 0.545 | 0.939 |
| P1 at T = 1 (the 192 only) | - | - | **1.767** | - |

- **Height error falls by about 15% (R24) to 18% (R229)**, and own-IoU rises by 0.010 to 0.012 from a box that already scores 0.927. The box leaves 0.073 of IoU to a perfect match; the regressor closes about 14 to 16% of it.
- **10x more data helps modestly** (gate values up by about 0.012 cells, 0.002 IoU), not enough to change a verdict.
- **The neighbour-profile baseline is not better than the box overall.** It is better on non-prism (0.635 against 0.673) and worse on prisms (0.143 against 0.0), so it loses overall (0.448 against 0.417). The regressor beats both.
- **The regressor slightly hurts prisms** (E 0.005 to 0.008 against 0.0 for the box), so the price of the gain on non-prisms is small but not zero.
- **Gain is uneven across cities** (R229 seed 0, mean E_box - E_model): Mississauga 0.216, Calgary 0.173, Edmonton 0.117, legacy0 0.107, Berlin 0.072, legacy1 0.061, Montreal 0.056, Tokyo 0.045, CapeTown 0.027, Boston 0.003, NewYork 0.000, legacy2 0.000.
- **41 to 45% of the gain is on columns next to the footprint edge.** Unrounded, unscaled outputs score about the same as the volume-consistent ones (E all 0.360 against 0.354).

## What it says about the policy

On the 192 diagnosis buildings the policy P1 (T = 1) has mean height error **1.77 cells** (same E definition), against 0.66 for the box and about 0.55 for the regressor. So P1's height profile is about 2.7 times worse than a box and about 3.2 times worse than a small supervised model
from the same inputs. The height information the inputs hold (modest as it is) is not what limits P1; P1 does not even reach box level. That is a modelling failure of the next-block ranking objective, not a property of the data.

## What it says about the win condition (the point of this chain)

Shape is predictable from the footprint, budget and city, but **the headroom is small**: a model trained directly on heights beats a flat extrusion by about 0.01 own-IoU and 0.06 cells. Any win condition that
rewards closeness to the real building can distinguish a good agent from a box by about one percent of IoU on average, unevenly by city. That is too little signal to drive a tournament reward on this coarse representation,
which agrees with the earlier closeness results.

## Deviations and notes

- **Implementation details not in the pre-registration text:** predictions are floored at 0.1 before the volume rescale (so the sum is positive); the epoch is chosen by the validation height error of the volume-consistent rounded prediction; one random symmetry per minibatch in training. None changes a gate.
- **The P1 comparison** (registered as "also reported") was added to the evaluation after the first evaluation run. The models were fixed, so the gate numbers are identical in both runs.
- **The 65 buildings dropped** are exactly the eval buildings with no coarse pieces; the test population is the registered 2,335.
- **Group ids** were mapped by name; a unit test checks that every eval name resolves in the train list.

## Limits

One test split. Column counts, not top heights, so overhangs and gaps are not in the target; own-IoU for non-ground-based buildings is capped. Gates were cleared narrowly, so a differently tuned or larger model could move the verdict; this result
says "predictable, slightly" and not "predictable, strongly". The group is a proxy for city style. The regressor is not a generator and says nothing about the variability of draws.

## Next step (owner's call; the pre-registered step 3 needs a go)

1. **Condition the policy on a height profile** (or add it as an auxiliary target) and re-measure P1's height error and draw-to-draw consistency. P1's 1.77 against 0.55 is the clearest measured gap in the chain.
2. **Stop looking for headroom in the coarse game.** The box leaves about 7% of own-IoU; the best learned model so far captures about 16% of that. Take the win-condition question to finer geometry, as the closeness notes proposed.
3. **Commit the pre-registrations, results and code** (none is committed), then choose 1 or 2.

## Stop

Nothing is trained beyond the regressors. Waiting for the owner.
