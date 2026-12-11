# Tournament step, Part 0 - results

*2026-11-17 (original), amended outcome appended below. Pre-registration: `tournament-preregistration.md` (not yet committed). Numbers: `vp_data/tournament/part0_iou_original.json`,
`part0_iou_original.npz`, `selection.json`, `extrude_posthoc.json`. Code: `scripts/voxel_placement/closeness.py`, `analyze_tournament.py` (7 tests in `test_closeness.py` pass).
Run in `venv_tournament` (the original `SDFusion/venv` lost `torch/bin/torch_shm_manager` and cannot import torch). No training was run.*

> **Superseded by the Amendment 1 outcome at the end of this note (verdict: COARSE GRID EXHAUSTED, no training).** The sections below record the original
> Part 0 under IoU (`vp_data/tournament/part0_iou_original.json`).

## Original Part 0 verdict (IoU): INSTRUMENT OK, TRAIN

R on the 300 generator-test footprints, K = 50 footprint-matched train buildings, 16^3 grid. Median, bootstrap 95% CI over footprints.

| arm | median R | 95% CI | mean blocks |
|---|---|---|---|
| real (par) | 0.856 | [0.840, 0.865] | 249 |
| P1 | 0.765 | [0.741, 0.781] | 335 |
| RL-B | 0.419 | [0.390, 0.437] | 398 |
| RL-A | 0.449 | [0.422, 0.464] | 416 |
| P512 | 0.401 | [0.382, 0.424] | 177 |

- **D0 passes.** real minus P512 = 0.455, real minus RL-A = 0.406 (limit 0.10). The distance sees the old exploit by a wide margin.
- **D1 passes.** real minus P1 = 0.090 (limit 0.05). There is headroom, but only 0.09.

## Post-hoc finding (not pre-registered): a flat box scores as well as a real building

Written after seeing par = 0.856. Trivial building: the footprint's full cells extruded to the height that spends the volume budget.

| building | median R | 95% CI |
|---|---|---|
| extruded box | **0.872** | [0.860, 0.891] |
| real | 0.856 | [0.840, 0.865] |
| P1 | 0.765 | [0.741, 0.781] |

The box is at least as close as the real building on 86% of footprints and beats P1 on 97%.

**What this means.** At 16^3 resolution real buildings are mostly footprint prisms, so max-IoU over 50 matched buildings rewards a plain extrusion. An agent
that learns "fill the footprint and stack evenly to the budget height" would score at or above par. Under the gates as registered it would pass W1 and W2
(a box has no tower and good coverage), and W3(c) would not flag it (box 0.872 against par 0.856 + 0.05). It could be labelled WINS AND HOLDS while teaching
only extrusion. The metric is good at rejecting the old tower exploit and weak at rewarding anything beyond box-likeness.

Not tested: whether the box is also what P1 under-delivers on (P1's 0.09 gap to par is probably footprint coverage and height, not detail).

## Needs an owner decision before any training (amendment, registered before training)

1. **Gate against the box.** Require the trained arm's median R to beat the extruded box's by a margin, or report R minus box R as the headline. In a
   tournament the per-footprint box R cancels out of the group advantage, so this changes the verdict only, not the gradient.
2. **A distance that can see roofs and setbacks.** IoU at 64^3 voxel resolution or a surface Chamfer / F-score, so detail beyond the coarse prism counts.
   This changes the reward and needs its own Part 0 (does real beat box under the new distance?).
3. **Accept it.** Treat "learn prism extrusion at the right height" as the goal of this step and say so.

Recommendation: 2, with 1 as the gate. If real does not beat the box under the finer distance, the coarse grid has no more to teach and the step should
not train.

## Limits

One seed of bootstrap (seed 0). The box baseline uses the footprint cells fully inside the footprint (`footprint_cells`), the same rule the legal mask uses.
The extruded box is not a legal build under `area` for every footprint (some ground cells may be unreachable), so it is a diagnostic of the metric only.
Part 0 reused the existing generations, which were made with the `area` rule and the v1 validator and policy.

## Stop

Per the pre-registration, stop for the owner. Nothing is trained until one of the options above is chosen.

---

## Amendment 1 outcome: COARSE GRID EXHAUSTED (no training is run)

Selection as registered in Amendment 1 / 1a: 300 eval footprints disjoint from the generator-test ones (seed 7, 25 per group), real buildings vs extruded boxes,
each candidate distance with max over the 50 aligned targets. `vp_data/tournament/selection.json`. Qualifying needs median (real - box) >= 0.05 with paired
one-sided Wilcoxon p < 0.05.

| distance | median real | median box | median paired gap | Wilcoxon p | qualifies |
|---|---|---|---|---|---|
| IoU | 0.849 | 0.877 | +0.000 | 1.00 | no |
| S, surface F1 (tol 1) | 1.000 | 1.000 | +0.000 | 1.00 | no |
| P, side-silhouette IoU | 0.955 | 0.975 | +0.000 | 1.00 | no |
| H, height profile | 0.943 | 0.953 | +0.000 | 1.00 | no |

No candidate qualifies, so by the registered rule the verdict is **COARSE GRID EXHAUSTED**. The confirmation on the original 300 (`part0`) was **not run**
(the registered rule stops at the selection). The original-300 IoU numbers above already show the same sign (box 0.872 against real 0.856).

### Diagnostics (post-hoc, on the same 300 selection footprints, not registered)

Run to check the result is not a bug or a saturation artifact.

- **The real building equals its own box exactly in 38% of footprints (114 of 300)** and the median IoU between a real building and the box of its own
  footprint and volume is **0.961** (mean 0.917). At coarse-piece resolution most real buildings are prisms.
- **Sign of the paired gap (real minus box) under IoU:** real closer than box on 13% of footprints, box closer on 49%, tied on 38%; mean gap -0.031. The box is
  the more typical building, so it sits closer to the 50 targets than the real building does. Silhouette and height profile show the same split (12 to 13% / 48%).
- **Surface F1 saturates:** the real building's best-of-50 F1 is exactly 1.0 for 72% of footprints (tolerance 1 cell is forgiving), so it cannot separate
  anything.
- **A finer voxel grid cannot help.** Every piece in the pilot data lies on the 4-voxel cell grid, so IoU at 64^3 equals IoU at 16^3 exactly (this corrects
  the "finer voxel resolution" suggestion in the first version of this note's recommendation). The candidates only reweight the same 16^3 information.

### What this means

A closeness win condition on this representation cannot reward a building for being more than a box. The tournament would converge to extrusion at the budget
height and could not be told apart from a copy of the typical building. That is a property of the coarse-piece data (cells of 4 voxels; the pilot game never
sees finer geometry), not of the reward design or the training algorithm. The old exploit (towers, empty footprint) is still easy for R to reject (D0 gaps
0.4), so a closeness reward would still stop that failure; it just cannot push beyond it.

### Next step (owner's call)

1. **Win on finer geometry.** Define the win on the underlying fine-resolution building (the source data behind the coarse pieces) so roofs, setbacks and
   openings are in the distance. This needs a representation the agents can act on (smaller blocks, or a second refinement stage); a new pre-registration.
2. **Accept extrusion as this game's goal** and measure only what a box cannot do: e.g. require agents to match the real building's height *variation* where
   the real building has setbacks (the 62% that are not exact prisms), reported on that subset only.
3. **Stop here** for the closeness win condition and keep the validator-plus-rules route (taper) for the coarse game.

Recommendation: 2 as a cheap test of whether any signal remains among the non-prism buildings, then 1 if it does. I would not train the tournament as registered.

## Stop

Nothing is trained. Waiting for the owner.

---

## Amendment 2 outcome: NO SIGNAL, CLOSENESS ROUTE CLOSED (no training)

Registered in `tournament-preregistration.md` Amendment 2 before any number was computed. `vp_data/tournament/nonprism.json`. Population: all 2,035 eval buildings with
pieces that are not generator-test footprints; 1,255 non-prism, 780 prism (the confirmation step is skipped after NO SIGNAL).

| distance | median real | median box | median paired gap | Wilcoxon p | real closer | box closer | qualifies |
|---|---|---|---|---|---|---|---|
| IoU | 0.832 | 0.867 | -0.028 | 1.00 | 25% | 75% | no |
| S, surface F1 | 1.000 | 1.000 | +0.000 | 1.00 | 5% | 27% | no |
| P, side silhouette | 0.935 | 0.967 | -0.027 | 1.00 | 21% | 75% | no |
| H, height profile | 0.938 | 0.954 | -0.011 | 1.00 | 23% | 76% | no |

- **Registered prediction held.** Predicted: box closer on about 79% of non-prisms, negative median gap. Observed 75 to 76%, gap -0.011 to -0.028.
- **Control (prisms): gap exactly 0 for all four distances**, as expected when the box equals the building. The instrument behaves.
- **The box is closer to the 50 neighbours than the real building even where the real building has structure**, because the max over matched buildings
  rewards the typical shape. Closeness to *other* buildings does not reward being a particular building.

### Descriptive results (registered, not gated)

- **Headroom beyond the box.** On non-prism buildings the box's own-building IoU with the real building has median 0.918 (mean 0.886). There is 8 to 11% of
  volume of structure left for any method to find.
- **The imitation policy loses to the box.** On the 192 non-prism buildings of the 300 generator-test footprints, P1's own-building IoU has median **0.762**
  against **0.917** for the box, and P1 is closer than the box on only **8%** of them (mean 0.726 vs 0.874). The policy reproduces the real building's coarse shape
  worse than a flat extrusion does.
- **Findability AUC 0.864** (5-fold CV logistic regression on footprint cell count, perimeter, bounding-box fill, budget and group). Whether a building is a prism is
  largely predictable from what the agent sees. I did not dissect which feature carries it (the group and the budget are the likely ones); it could partly be
  dataset structure (a source city, or budget arithmetic) and not shape knowledge.

### What this means

- The closeness-to-other-buildings win condition is closed on this representation: it cannot prefer a real building over a box, with or without prisms in the mix.
- **The one comparison that does have headroom is against the building's own real shape**, where the box scores 0.89 on average and P1 only 0.73. That is the
  "match the footprint's own building" option (A) of the original options, not the K-neighbour one. It is closer to supervised imitation, which is the risk of
  reproducing one building per footprint, and it is the only check so far where a learned policy is clearly below a trivial baseline.

### Next step (owner's call)

1. **Pre-register an own-building win condition** (R = IoU with the footprint's own real building, evaluated on held-out footprints, box and P1 as references, gain
   over the box as the headline). It has measured headroom (P1 0.73, box 0.89, ceiling 1.0). It needs a clear statement that this is imitation by another name, and
   a check that agents beat the box on non-prisms, not only on prisms.
2. **Stop the closeness work** and take the finding that P1 is below a box on non-prism buildings to the policy step instead (is the imitation policy undertrained, or is
   the coarse game unlearnable from footprint and budget alone?).
3. **Finer geometry** as in Amendment 1's list.

Recommendation: 2 first. A learned placement policy that loses to a trivial extrusion on 92% of non-prism buildings is a bigger problem than the choice of RL reward,
and any win condition built on top of it will inherit it. Option 1 afterwards, once the policy beats the box.

## Stop

Nothing is trained. Waiting for the owner.

---

**Correction (from `policy-diagnosis-results.md`).** The recommendation above that the policy losing to a box is "a bigger problem than the choice of RL reward" was overstated: own-building IoU against a box favours a central estimate over a sample, and the registered diagnosis did not replicate. See that note for the descriptive evidence.
