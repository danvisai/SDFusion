# Does a height-profile input fix the policy's height error? - results

*2026-11-19. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Scored exactly as `height-conditioning-preregistration.md` (committed before training). Numbers: `vp_data/policy_diag/height_conditioning.json`. Script: `analyze_height_conditioning.py`.*

## Registered verdict: CONDITIONING FIXES HEIGHTS

Both gates hold for PH-pred, the deployable arm (192 non-prism buildings, 4 draws each, per-building means, PH-pred against P1):

| gate | threshold | PH-pred | PH-real (ceiling) |
|---|---|---|---|
| C1 mean height-error reduction, 95% CI lower bound > 0 | >= 0.5 cells | **0.619** [0.522, 0.716] | 0.592 [0.497, 0.691] |
| C2 median own-IoU gain, one-sided Wilcoxon p < 0.05 | >= 0.05 | **0.074** (p = 7e-22) | 0.066 (p = 1e-21) |

C1 holds with a lower bound only just above the 0.5 threshold on the mean (the CI straddles it for PH-real: mean 0.592, lower bound 0.497); the gate is on the mean, so it passes, but it is not a wide margin.

## What the policy does now

| | P1 (control) | PH-pred | PH-real | box |
|---|---|---|---|---|
| mean height error E (cells) | 1.751 | 1.132 | 1.159 | 0.66 (all 192, from the regressor note) |
| median own-IoU | 0.771 | 0.871 | 0.867 | 0.917 |
| share of buildings closer than the box | 3.1% | 13.5% | 14.1% | - |
| beats the box (gap >= 0.02, p < 0.05) | no | **no** (gap -0.034) | **no** (gap -0.038) | - |
| draw-to-draw diversity (1 - IoU) | 0.305 | 0.127 | 0.158 | - |
| rollouts reaching the budget | 96.6% | 100% | 100% | - |
| column coverage / precision (median) | 0.967 / 1.0 | 0.977 / 1.0 | 0.973 / 1.0 | - |

P1's mean E here (1.751) reproduces the 1.767 of the regressor note. Held-out next-block ranking also improved slightly: top-1 0.073 against 0.063, top-5 0.260 against 0.235.

## Reading

- **The height error is largely a modelling failure that an input repairs.** Handing the policy a height profile cuts its height error by about a third (1.75 to 1.13) and lifts median own-IoU by 0.10 (0.771 to 0.871). It also makes the policy much more consistent: draws of the same building differ half as much and every rollout completes.
- **It does not reach the box.** PH-pred still has about 1.7 times the box's height error (1.13 against 0.66) and 0.046 less median own-IoU (0.871 against 0.917). It beats the box on 13.5% of buildings. "Beats the box" fails for both arms.
- **Profile quality is not the limit.** PH-real, given the true profile, does no better than PH-pred (E 1.159 against 1.132, IoU 0.867 against 0.871). The policy uses the channel only partly: it does not reproduce a profile it is handed. The remaining gap is in how the policy turns a profile into blocks, not in the profile. The registered branch "PROFILE QUALITY LIMITS IT" is therefore not the explanation.
- **Consequence for the RL question.** A height input recovers most of the distance between P1 and the box but not the last part, and the box's own headroom over a typical building is about 0.01 own-IoU (`height-predictability-results.md`). A tournament reward on closeness still has very little signal to separate agents once they are near the box.

## Deviations and limits

- No deviation from the registered design. The scorer was smoke-tested before any PH rollout existed (P1 fed in as every arm gave zero gaps and P1's 1.751 / 0.771).
- One training seed per policy, one split, 192 buildings, as registered. The conditioned policy shares training buildings with the regressor, so train-time profiles are cleaner than the predicted ones used at inference; PH-real separates that, and it shows no benefit from the cleaner profile.
- The profile enters as a hard input channel. Whether predicting the profile as an auxiliary target works better is not tested. Column counts ignore overhangs. Own-IoU against one real building penalises plausible alternatives.
- The "real building" is the coarse octree version, about 70 to 77% of the fine volume (an inner approximation of tilted buildings), so every closeness number is against that.

## Next step (owner's call)

1. Make the profile an auxiliary target (the policy predicts heights itself), or add a height-coordination term, and test whether it closes the remaining gap to the box.
2. Stop here on the coarse game and take the win-condition question to finer geometry (the 64-voxel fine occupancy, not the octree pieces).
3. Test whether the coarse octree target distorts earlier conclusions by scoring a few arms against the fine occupancy.

Nothing is trained beyond PH. Waiting for the owner.
