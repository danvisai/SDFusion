# Why does the imitation policy lose to a box? - results

*2026-11-17. Pre-registration: `policy-diagnosis-preregistration.md` (not yet committed). Numbers: `vp_data/policy_diag/` (`report.json`, `knn.json`, `agree.json`, `roll_*.pkl`).
Code: `scripts/voxel_placement/policy_diagnosis.py`. Agent-run, one seed per arm, 192 non-prism buildings, nothing trained.*

## Verdict as pre-registered: HARNESS DID NOT REPLICATE, nothing read

The registered replicate check needed the P1 T = 1 median own-building IoU within 0.03 of the earlier 0.762. It is **0.801** (0.039 away), so by the rule no diagnosis is read.

**The check was too strict, my design error, not a harness bug.** Post-hoc, on the same 192 buildings: the earlier and new medians each lie inside the other's bootstrap 95% interval ([0.72, 0.804] and [0.755, 0.827]); the means agree (0.726 and 0.731);
the paired new-minus-old difference is mean +0.005 (two-sided Wilcoxon p = 0.56); the per-building correlation between two independent draws is only 0.62. A median over 192 buildings
of a stochastic rollout moves by about 0.04 from seed to seed, so a 0.03 tolerance could not have passed reliably. The rule was not changed after seeing this. What follows is
descriptive and is **not** the registered diagnosis.

## Descriptive results (own-building IoU against the real building, 192 non-prism buildings)

| arm | median | mean | closer than the box | complete |
|---|---|---|---|---|
| box (reference) | 0.917 | 0.874 | - | - |
| P1, T = 1 | 0.801 | 0.731 | 8.9% | 97.4% |
| P1, T = 0.5 | 0.685 | 0.667 | 8.3% | 100% |
| P1, T = 0.25 | 0.628 | 0.590 | 7.3% | 100% |
| P1, T = 0 (argmax) | 0.315 | 0.373 | 1.0% | 100% |
| P2 (229k buildings), T = 1 | 0.804 | 0.744 | 8.3% | 97.4% |
| P2, T = 0 | 0.417 | 0.464 | 2.6% | 100% |

No arm beats the box (all Wilcoxon p = 1).

**Q1, decoding.** Sharpening the sampling makes things much worse, monotonically (0.80, 0.68, 0.63, 0.32). The loss is not sampling noise that a lower temperature removes.
**Data scale.** 10x more training data (P2) changes nothing (0.804 against 0.801 at T = 1).

**Q2, retrieval (own IoU with the real building).** Box 0.917; oracle best of 50 matched neighbours, chosen with hindsight 0.841; budget-matched neighbour 0.745; highest-footprint-IoU neighbour 0.627; typical neighbour 0.586.
The oracle is 0.065 **below** the box. Limit: the neighbours are not rescaled to the volume budget and the box uses it exactly, so this comparison favours the box. P1 (0.801) beats every non-oracle neighbour rule.

**Q3, policy skill.** Training loss fell 2.44 to 1.96 and moved 0.97% between the last two epochs (converged). Given the real prefix at 25%, 50% and 75% of the build, the policy's top-ranked legal block lies entirely inside the real building
in 99%, 98% and 96% of buildings, against 84%, 70% and 47% for the pool (lift 1.2, 1.4, 2.0). Limit: "inside" is easy for small blocks, so this is weak evidence of shape skill.

**Q4, where P1 loses.** Column coverage 0.98 and precision 1.0 (P1 occupies almost exactly the real building's columns; the footprint rule does this). **Height error 1.35 cells against 0.49 for the box.** The loss is the vertical profile, not where it builds.

**Consistency of P1's draws (extra, post-hoc).** Two independent P1 draws for the same footprint and budget agree with each other at mean IoU 0.689, but a draw agrees with the real building at 0.729,
and with a P2 draw at 0.715; a draw is closer to the real building than to another draw on 76% of buildings.

## What the descriptive evidence suggests (post-hoc, not a registered diagnosis)

- **The policy is not undertrained and decoding does not fix it.** Loss has converged, 10x data does nothing, sharper decoding is far worse.
- **The own-IoU-versus-box comparison is not a fair test of a generator.** A box is a central estimate; an unbiased sample from even a perfect conditional model of buildings would score below it when
  real buildings vary. P1 is also **over-dispersed**: its draws differ from each other more than from the real building (0.689 against 0.729), so some of its randomness is avoidable.
- **Together:** P1's samples are centred near the real building but too variable in height. The failure is height-profile coordination, which a next-block ranking objective (real block against random legal alternatives) does not train directly.
- **I overstated one conclusion earlier.** I wrote that "a learned placement policy that loses to a trivial extrusion on 92% of non-prism buildings is a bigger problem than the choice of RL reward".
  The box beating P1 on own-IoU is partly the metric (central estimate against sample) and cannot by itself show the policy is bad. The registered Q2 check is also biased toward the box, as noted.

## What would settle it (needs a go and a pre-registration)

1. **A fair information test.** Train a small supervised height-field regressor on the train buildings (footprint, budget, group in; column heights out) and compare its height error on the 192 buildings against the box's 0.49 cells.
   If it beats the box, shape is predictable from the inputs and a policy could use it; if not, the coarse game really is about a box.
2. **A fair generator test.** Judge generators by distribution (draw-to-draw against draw-to-real consistency, the S1 to S8 statistics) and not by own-building IoU against a point estimate.
3. If 1 passes: give the policy the height profile (as conditioning or as an auxiliary target) and re-measure the over-dispersion above.

## Stop

Nothing was trained. Waiting for the owner.
