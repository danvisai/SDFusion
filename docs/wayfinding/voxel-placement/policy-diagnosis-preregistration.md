# Why does the imitation policy lose to a box? - diagnosis pre-registration

*2026-11-17. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written before any number below is computed.
Follows `tournament-part0-results.md` (Amendment 2 outcome). Diagnostic only: nothing is trained.*

## Question

On the 192 non-prism buildings among the 300 generator-test footprints, the imitation policy P1 (N = 1, area rule) reproduces its real building with median own-building
IoU 0.762, against 0.917 for the extruded box (the box built from the footprint cells and the volume budget), and is closer than the box on only 8% of them. Is that
(a) a **decoding** problem (the way blocks are sampled), (b) an **information** limit (footprint and budget do not determine the shape beyond a box), or (c) a **policy**
problem (undertrained, or trained on an objective that does not give shapes)?

## Fixed setup

- **Population.** The 192 non-prism buildings (`closeness.is_prism`) of the 300 generator-test footprints (`generator_test_footprints`, seed 0), same budgets and footprints as
  every earlier arm.
- **Score.** Own-building IoU on the 16^3 grid (finished building vs the real building, same footprint, no symmetry). The reference is the box. **"Beats the box"** means
  the paired median of (own IoU - box own IoU) >= 0.02 and a one-sided Wilcoxon p < 0.05 (< 0.0167 where three temperatures are compared).
- **Rollouts.** Exactly `generate.py` with the area rule and no validator: pool of up to 512 uniformly sampled legal blocks per step, one block drawn from the policy
  softmax divided by temperature T (T = 0 means argmax), until the volume budget, no legal move, or 800 steps. New seeds (offset 17), so T = 1 is a replicate of P1, not a
  copy of the earlier draw.

## Q1: decoding

Arms: P1 (`vp_data/policy/model.pt`, 24,000 train buildings) at T = 1, 0.5, 0.25, 0; P2 (`policy_v2/model.pt`, 229,296 train buildings, 1 epoch) at T = 1 and 0.
- **DECODING** if any P1 temperature below 1 beats the box (the sampling noise is what loses).
- Replicate check: P1 at T = 1 must land within 0.03 of the earlier median 0.762, otherwise the harness is not the earlier one and nothing below is read.
- Data scale, descriptive: P2 against P1 at the same T (does 10x data help own-IoU).

## Q2: information

For each of the 192 buildings, the 50 footprint-matched train buildings (as in the tournament step, aligned, excluding nothing since these are eval buildings) give four predictors of
the real building: **nbr1** (the target with the highest footprint IoU), **nbrB** (among the 50, the one whose volume is closest to the budget), **typical** (the median own-IoU over
the 50) and **oracle** (the best own-IoU over the 50, chosen with hindsight, an upper bound on any retrieval rule).
- **INFORMATION-LIMITED** if the paired median of (oracle - box) < 0.03 (even the best of 50 neighbours, picked with the answer in hand, barely beats a box).
- **RETRIEVAL BEATS THE BOX** if nbr1 or nbrB beats the box: then a nearest-neighbour baseline is the bar the policy has to pass.

## Q3: policy skill, descriptive

- **Convergence.** Relative drop of the policy's mean train loss between its last two epochs (`policy/result.json` `train_log`).
- **Teacher-forced agreement.** For each of the 192 buildings, at 25%, 50% and 75% of its real piece list as the placed prefix: the share of the policy's top-ranked legal block (pool of
  512, area rule) that lies entirely inside the real building, against the share of the pool that does. Lift = the first over the second.

## Q4: how P1 loses, descriptive

For P1 (T = 1 replicate) and for the box, against the real building: column coverage (share of the real building's occupied columns that are occupied), column precision (share of
occupied columns that are real ones), and the median absolute height error over columns occupied in both, in cells.

## Diagnosis (decision table, in this order)

1. **DECODING** if Q1 says so. The fix is the sampling rule, and the earlier policy numbers (and the RL start point) were measured with the wrong one.
2. **INFORMATION-LIMITED** if Q1 does not and Q2 says INFORMATION-LIMITED. The coarse game's ceiling is about a box; no policy training or reward will reach beyond it from footprint and budget.
3. **POLICY-LIMITED** otherwise: neighbours hold shape that a learned policy could use (oracle - box >= 0.03) or retrieval beats the box, yet P1 does not. Q3 and Q4 then say whether it is
   convergence, objective mismatch or data scale (P2).

## Limits stated in advance

Own-building IoU against a single real building penalises plausible alternatives (a policy can be wrong and fine). 192 buildings, one seed per arm. T < 1 on a pool of 512 random
legal blocks is not full search: argmax over a random 512 subset. The oracle in Q2 uses hindsight and is not a method. P2 was trained 1 epoch (the scale step's setting), not tuned.

## Stop rule

After scoring, write the result and stop for the owner. Retraining, a retrieval baseline as an arm, or any change to the game starts only on a go.
