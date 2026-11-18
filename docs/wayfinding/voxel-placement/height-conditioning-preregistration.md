# Does a height-profile input fix the policy's height error? - pre-registration

*2026-11-18. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written before the conditioned policy is trained and before any
of its rollouts exist. Step 3 of `height-predictability-results.md` (option 1, "condition the policy on a height profile"). Gates are fixed here.*

## Question

P1's mean column-height error on the 192 non-prism diagnosis buildings is 1.77 cells (T = 1); the box scores 0.66 and the height regressor about 0.55. Is that gap a modelling failure of
the next-block ranking objective that **handing the policy the height profile** repairs, and does fixing heights bring the policy's own-building IoU towards the box (P1 median 0.762, box 0.917)?

## Design (fixed)

- **Policy PH.** The same `validator.Validator` as P1 with `fp_channels = 2`. Channel 0 is the footprint as before. Channel 1 is the **height plane**: every footprint cell (4 x 4 voxels) holds
  `h / 16`, `h` = the real building's column height in cells (as `height_regressor.column_heights`); 0 outside the footprint cells. Nothing else changes: same listwise loss
  (real next block against 15 uniform legal alternatives), 24,000 train buildings (`vp_data/pilot/train.npz`), 6 epochs, batch 32, lr 3e-4, seed 0, same sampler, same area rule.
  Trained on the **real** profile of its own training building. No gate is tuned on the eval split.
- **Profiles at inference (the 192, same footprints and budgets as every earlier arm).**
  - **PH-pred (deployable, the tested arm):** the volume-consistent, rounded prediction of the R229 regressor (seed 0, `vp_data/height_reg/R229_s0.pt`), which sees only footprint, budget and city.
  - **PH-real (ceiling, descriptive):** the real profile of that building.
- **Control.** P1 (`vp_data/policy/model.pt`), same rollout harness (`policy_diagnosis.rollout`: pool of up to 512 legal blocks, softmax at T = 1, area rule, budget stop).
- **Rollouts.** 4 draws per building per arm, seed offsets 17, 18, 19, 20 (`[offset, building]`). Draw 0 of P1 is `policy_diag/roll_P1_T1.pkl`; draws 1 to 3 are new. A rollout that does not reach the budget
  is kept as is (as in every earlier arm).
- **Metrics (per building, mean over its 4 draws).** **E** = mean over footprint columns occupied in the real building of |generated column count - real column count| (the definition of
  `height_regressor.evaluate`'s P1 figure). **Own-IoU** on the 16^3 grid against the real building. **Diversity** = `closeness.pairwise_diversity` of the 4 draws.

## Gates (paired over the 192, PH-pred against P1)

- **C1 (height):** mean over buildings of (E_P1 - E_PH-pred) >= 0.5 cells, bootstrap 95% CI lower bound > 0 (10,000 resamples, seed 0). That takes P1's 1.77 to about 1.27 or better.
- **C2 (shape):** paired median of (own-IoU_PH-pred - own-IoU_P1) >= 0.05 and one-sided Wilcoxon p < 0.05.

Verdict:

- **CONDITIONING FIXES HEIGHTS** if C1 and C2 hold.
- **HEIGHTS FIXED, SHAPE NOT** if C1 holds and C2 does not (the heights improve but the buildings do not move towards the real ones).
- **POLICY IGNORES THE CHANNEL** if C1 fails **and** PH-real also fails C1 (with E_PH-real compared against E_P1 the same way): the architecture does not use the input.
- **PROFILE QUALITY LIMITS IT** if C1 fails for PH-pred but holds for PH-real.

## Also reported, no gate

- PH-pred and PH-real against the box (the earlier "beats the box": paired median own-IoU gap >= 0.02 and p < 0.05); share of buildings closer than the box; coverage, precision and the
  height error on the columns occupied in both, as in the diagnosis (Q4).
- Diversity of P1, PH-pred, PH-real, and the 192 buildings' budget-reaching rate.
- Mean train loss of PH against P1 (last epoch) and the top-1 / top-5 held-out ranking accuracy from `policy.py` (P1: 0.063 / 0.235).

## Pre-stated expectations (not gates)

I expect C1 to hold for PH-real, because the channel is directly informative, and for PH-pred to land between P1 and the box on E. I expect own-IoU to rise but stay below the box: the regressor's
own-IoU headroom over the box is about 0.01, and a stochastic policy pays a sampling penalty the box does not. If PH-pred beats P1 but not the box, that is the expected outcome and not a failure.

## Limits stated in advance

One training seed per policy, one train/eval split, 192 buildings. The regressor and PH share training buildings, so the real profile seen in training is more reliable than the predicted one at inference
(train-test mismatch; PH-real separates that). Column count again ignores overhangs. Own-IoU against a single real building penalises plausible alternatives. The profile is a hard input here;
whether the policy should predict it itself (auxiliary target) is not tested.

## Files (written after this note is committed)

`validator.py` takes `fp_channels` already; `policy.py` gains a `--height-plane` option, a `height_plane` helper and tests; `policy_diagnosis.py` gains profile-conditioned rollouts and
`scripts/voxel_placement/analyze_height_conditioning.py` scores the gates. Outputs in `vp_data/policy_ph/` and `vp_data/policy_diag/`. Tests must check: the height plane equals the column heights
of the pieces; a conditioned and an unconditioned model agree when channel 1 is zero-initialised; the 4-draw seeds are distinct and reproducible.

## Stop rule

After scoring, write the result and stop for the owner. An auxiliary-target arm, joint training with the regressor, or any RL start from PH happens only on a go.
