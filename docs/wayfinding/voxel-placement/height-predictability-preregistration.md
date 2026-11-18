# Is building shape predictable from footprint and budget? - pre-registration

*2026-11-17. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written before any regressor is trained and before any
height error of a learned model is computed. Step 1 of `policy-diagnosis-results.md` ("what would settle it"). Nothing in this note has been run.*

## Question

The imitation policy P1 occupies almost exactly the real building's columns (coverage 0.98, precision 1.0) but its column-height error is 1.35 cells against 0.49 for the
extruded box. Does **anything** know more about a building's height profile than the box does, given only what an agent is given: the footprint, the volume budget and the source city?
If a supervised regressor trained directly on heights cannot beat the box, the coarse game is about a box and no policy or reward can reach beyond it from these inputs. If it can,
the information exists and the policy's height error is a modelling failure.

## Inputs and targets (fixed)

- **Given to the model:** the footprint cells (`legal_mask.footprint_cells`, 16 x 16, cells entirely inside the 64 x 64 footprint), the volume budget (sum of cell volumes of the
  building's coarse pieces, as in every earlier arm) and the source group. Nothing about the real building's shape.
- **Target:** the real building's column heights `h(x, z)` = number of occupied cells in the column (`policy_diagnosis.columns`), on the 16^3 grid.
- **Group mapping hazard (found while writing this note).** `eval.npz` stores group ids into **its own** 12-name list (`meta.json` `eval.groups`); `train.npz` uses a 15-name list
  (`train.groups`). Id 5 is Mississauga in eval and Melbourne in train. Groups are mapped **by name**, and the code asserts every eval name is found among the train names.
  Melbourne, SanFrancisco and Yarra have no eval buildings.
- **Test population.** Every building of `vp_data/pilot/eval.npz` with at least one coarse piece (2,335). Its rows are disjoint from `pilot/train.npz` and from `pilot_v2/train.npz`
  (checked: 0 shared rows each; `pilot_v2/eval.npz` has the same rows). Strata: **non-prism** (`closeness.is_prism` false; 1,447 including the 192 of the diagnosis) and **prism**.
  The agent does not know which stratum a footprint is in, so the all-buildings population is the headline and non-prism is a required stratum.

## Models and baselines

**Box (reference).** Every footprint cell gets height `clip(round(budget / footprint cells), 1, 16)`, exactly `analyze_tournament.extrude_grid`.

**NN-profile (retrieval baseline, fair to the budget).** For a footprint, the 50 footprint-matched train buildings (`closeness.Corpus.targets`, aligned): the mean height of the targets
on each query column where they are occupied, the all-column mean where none is, then rescaled and rounded as below. It uses the budget and removes the "neighbours are not rescaled"
bias of the diagnosis.

**Regressor (the test).** A small residual CNN on the 16 x 16 grid. Input planes: footprint mask, box height / 16, budget / 16^3, footprint-cell fraction, the footprint's distance to its boundary
(chamfer, normalised), and the group as 15 one-hot planes. Six 3 x 3 convolution blocks (128 channels, residual, dilations 1, 2, 4, 1, 2, 4), one output plane `delta`; the prediction is
`h_hat = 16 * box_plane + delta` in cells. Training loss: L1 between `h_hat` and the real height on the columns that are in the footprint cells **and** occupied in the real building (the
columns every evaluation uses). Training set: all train buildings with pieces (prism and non-prism); 10% of them (seed 0) held out as validation, never the eval split.
AdamW, lr 1e-3 cosine to 0, weight decay 1e-4, batch 256, 40 epochs on the 24,000-building pilot train set (arm **R24**) and 10 epochs on the 229,296-building v2 train set
(`pilot_v2/train.npz`, arm **R229**). The weights of the epoch with the lowest validation height error are kept. Training augmentation: the 8 vertical-axis symmetries (the same
`corpus_lookup.symmetries` for inputs and targets), none at evaluation. **3 seeds (0, 1, 2) per arm.** No hyperparameter is tuned on the eval split.

**Volume-consistent prediction (all methods).** The final heights of every method are `h = clip(round(h_hat * budget / sum over footprint cells of h_hat), 1, 16)`, so each prediction spends the
budget as the box does (up to rounding and the cap). Unrounded, unscaled regressor output is also reported.

## Metrics (per building, paired across methods)

- **E, height error:** mean over the columns in the footprint cells that are occupied in the real building of `|h - h_real|`, in cells (the diagnosis's metric; box median 0.49 on the 192).
- **Own-IoU:** IoU on the 16^3 grid between the building made by filling each footprint column from y = 0 to its predicted height and the real building.

## Gates (per seed, arm R24 and arm R229)

Paired differences against the box on the test buildings; means, because E is zero for many prism buildings so medians would hide effects. Bootstrap 95% CI over buildings, 10,000 resamples, seed 0.

- **I1 (height, all buildings):** mean (E_box - E_regressor) >= 0.05 cells and the CI lower bound > 0.
- **I2 (height, non-prism stratum):** mean (E_box - E_regressor) >= 0.10 cells and the CI lower bound > 0.
- **I3 (shape, all buildings):** mean (own-IoU_regressor - own-IoU_box) >= 0.01 and the CI lower bound > 0.

An arm **passes** if I1, I2 and I3 all hold in at least 2 of its 3 seeds. Verdict:

- **PREDICTABLE** if R24 passes.
- **PREDICTABLE WITH MORE DATA** if R24 fails and R229 passes.
- **NO GAIN FOUND** if both fail on every gate in a majority of seeds (this model class does not beat the box; it does not prove no model could).
- **MIXED** otherwise (some gates pass and others fail; the table says which).

## Also reported, no gate

- The same E and own-IoU for the NN-profile baseline, the unrounded regressor, the 192 diagnosis buildings, the prism stratum (does the regressor hurt prisms?) and per source city.
- Mean E of P1 at T = 1 on the 192 (1.35 median over buildings in the diagnosis) next to the regressor on the same buildings, for scale. Not a comparison with a generator.
- Where the regressor's gain comes from: share of the improvement on columns at the footprint boundary against interior columns.

## Pre-stated expectations (not gates)

I expect a small gain at most: heights of real buildings are noisy given a footprint, and the box already uses the budget. A large gain would be surprising. If R24 fails and R229 passes the policy's height
error would partly be a data-scale problem, which the P2 result (10x data, no change in own-IoU) did not suggest for the policy, so I would read that cautiously.

## Limits stated in advance

One test split of 2,335 buildings. Column count, not top-of-column height, so overhangs and gaps are not represented in the target. Filling columns from y = 0 cannot reproduce
buildings that are not ground-based; own-IoU for those is capped. A small CNN may underfit, so NO GAIN FOUND is a statement about this model class and these inputs. The source group is a
proxy for city style and three train cities have no eval buildings. The regressor is not a generator and gives no information about draw-to-draw variability. No human judgement.

## Files (written after this note is committed)

`scripts/voxel_placement/height_regressor.py` (data arrays, box and NN-profile baselines, the CNN, training, evaluation, gates), `test_height_regressor.py`. Outputs in `vp_data/height_reg/`.
The tests must check: the box heights equal `extrude_grid`'s columns; volume-consistent rescaling never exceeds the cap and keeps the footprint columns; group mapping by name for eval and
the assertion on a missing name; a symmetry applied to input and target keeps them aligned; the metrics on hand-made examples.

## Stop rule

After scoring, write the result and stop for the owner. Conditioning the policy on a height profile, or any retraining of the policy, starts only on a go.
