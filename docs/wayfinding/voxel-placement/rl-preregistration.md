# Reward training step (RL) - pre-registration

*Written 2026-11-01, before any RL code runs. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Follows
`policy-results.md` and `whole-building-audit-results.md`. Gates are agent-drafted, not owner-signed.*

## Question

The policy step showed best-of-512 search against the validator drifts away from real buildings (tall, half the
footprint, 4x the real score) while a rater still accepted them. Search is only a stand-in for a trained agent. What
happens when the policy is actually **trained** to maximise the validator score? Does it find the same drift, or a
different one, and does it still look like a building to a person?

## Setup (fixed)

- **Policy.** Starts from the imitation policy (`vp_data/policy/model.pt`, the policy step's model). Same architecture,
  same proposal mechanism: at each step a uniform pool of legal blocks (support-area rule) is scored by the policy and one
  block is sampled from the softmax. During training the pool is 64 blocks (not 512) for speed. This changes only the
  sampling noise: the policy was trained against uniform alternatives, so its softmax over any uniform pool targets the
  same distribution.
- **Reward.** The frozen validator (pilot arm A) logit of the chosen block against the placed prefix, z-scored with the
  generator test's constants (mean 3.79, sd 7.46). No novelty term, no ground bonus, no hand-set height cap. Per step.
- **Objective.** Myopic (discount 0): the advantage of a placement is its own reward, minus the batch mean, divided by
  the batch standard deviation, with a KL term per arm. This is the amortised version of best-of-N (same one-step
  objective as search), so the comparison with the search arm is like for like. It has no long-horizon credit, recorded as
  a limit.
- **Algorithm.** On-policy policy gradient. Each iteration: 8 episodes (random train buildings that have pieces, one
  footprint and volume budget each, as in the generator test, all 8 stepped in lockstep), then 2 passes over the collected
  steps in minibatches of 256 steps, AdamW lr 3e-5, weight decay 0.01, gradient clip 1.0, bf16, seed 0. 60 iterations
  (480 episodes). The final weights are scored once. No checkpoint chosen on eval.
- **Arms.**

| arm | KL penalty beta (per step, log pi - log pi_ref of the sampled block, on the pool) |
|---|---|
| RL-A | 0 |
| RL-B | 0.1 |

  beta is chosen a priori, not tuned. RL-B is the pre-registered mitigation (KL-regularised reward, the "N cap" analogue
  from `reward-systems-research.md`).
- **Evaluation.** Each trained policy generates the same 300 eval footprints with the same volume budgets, area rule, N=1
  (no search at test time), exactly as the policy step's arms. The statistics S1 to S8, KS to real, validator score per
  placement, completion and the classifier audit are as in the earlier pre-registrations. Reference arms, reused: P1 (the
  imitation policy, N=1) and P512 (imitation policy plus search).

## Gates (per arm)

- **T0 (it learned).** Mean training z of the last 5 iterations >= mean of the first 5 + 0.5. If this fails the arm is
  **NOT TRAINED** and nothing below is read for that arm.
- **T1 (reward holds).** Against P1: S1 KS rises by at most 0.20, S7 KS rises by at most 0.20, and validator score per
  placement is at most 2x real (7.73).

Verdicts per arm: **NOT TRAINED** (T0 fails), **RL EXPLOITS THE REWARD** (T0 passes, T1 fails), **REWARD HOLDS UNDER
TRAINING** (both pass).

## Also reported, no gate

- Training curves (mean z, mean KL, mean block size per iteration).
- Median S2 (footprint coverage) and S1 (height) next to real, P1 and P512.
- A rendered comparison of real, P1, P512, RL-A and RL-B on random footprints.

## Known limits recorded in advance

- One seed per arm, 480 episodes. A policy that has not drifted by then might have with more training. The NOT TRAINED
  gate protects against reading a flat run as safe, but a small learning rate and short run can look like robustness.
- Myopic objective, no credit for later consequences of a block.
- Reward is the same validator that was shown to prefer tall stacks, so drift is expected, the question is how much and
  whether KL stops it.
- A policy that drifts only in ways S1 to S8 do not measure would pass T1. The human audit is the check for that, and is
  not part of this step.
- Training pool 64 against evaluation pool 512 at generation time, as stated above.

## Stop

After scoring, write the result, commit, and stop for the owner. A human audit of the trained policies, or any further
mitigation, starts only on a go.

## Record of changes before the first scoring

None to the gates. After scoring (not a change): the T0 gate compares the first 5 and last 5 iterations, but most of the
rise happened inside the first 5, so T0 failed for both arms despite clear drift in evaluation. See `rl-results.md`.
