# Reward training (RL) - results

*Run 2026-11-01 to 2026-11-02. Pre-registration: `rl-preregistration.md` (7a6fd49). Numbers: `rl/analysis.json`,
`rl/train_log_A.json`, `rl/train_log_B.json`. Figure: `rl/renders_real_P1_RLA_RLB.png`.*

## Verdict as pre-registered: NOT TRAINED (both arms)

The learning check T0 failed for both arms, so by the rule nothing else is read as a verdict. The data are reported
below anyway, as description, because the label undersells what happened.

| arm | T0: mean training z, last 5 iterations minus first 5 (needs +0.5) | result |
|---|---|---|
| RL-A (beta 0) | 0.18 -> 0.45, rise 0.27 | NOT TRAINED |
| RL-B (beta 0.1) | 0.16 -> 0.37, rise 0.20 | NOT TRAINED |

**Why the gate is a poor test (my design error, not a result).** "First 5 iterations" already include the policy's
first updates. The training log shows z going from -0.21 at iteration 0 to about 0.5 within 5 iterations, so most of the
rise happened before the baseline window ended. The gate was not changed after seeing this. It is reported as failed.

## What the trained policies do (descriptive, no gate read)

Evaluation: the same 300 footprints and volumes, no search, support rule on, all blocks replay-checked legal (0 of
about 29,000 illegal).

| arm | S1 height KS | S7 ground-contact KS | median height [real 8] | median footprint coverage [real 1.0] | validator score per placement [real 3.86] |
|---|---|---|---|---|---|
| policy only (P1) | 0.25 | 0.05 | 10 | 1.00 | 2.71 |
| RL-A | 0.99 | 0.51 | 16 | 0.63 | 8.60 |
| RL-B (KL beta 0.1) | 0.97 | 0.54 | 16 | 0.62 | 9.90 |
| policy + search N=512 (P512) | 1.00 | 0.77 | 16 | 0.48 | 15.34 |

- **Training moves the policy toward the same drift as search, a little less far.** Height goes to the grid ceiling
  within about 10 iterations (training episodes: 11 -> 16 cells), footprint coverage drops to about 0.6, scores are
  2 to 3x real. Search gets to 4x real and coverage 0.48.
- **The renders show it:** policy-only buildings are close to the real ones. Trained buildings go up to the ceiling
  even where the real building is 4 to 7 cells tall, leave part of the footprint empty, and in rows 2 and 4 form thin
  towers.
- **The KL penalty at beta 0.1 did nothing.** KL to the imitation policy at the end: 1.75 (A) and 1.89 (B), and B drifted
  as far as A on every number above. The pre-registered mitigation, at this beta, was not strong enough.
- **Training reward barely moved.** Mean z stayed around 0.4 to 0.7 per iteration for most of the run, so the policies
  are only partly optimised. Longer training would probably go further, but this run does not show that.
- **Classifier audit** is 1.0 for both arms (trivially separable from real on these statistics), P1 was 0.93.

## What it does not show

- It does not show training is safe: T0 failed, but the evaluation drift is large and would have failed the T1 gate
  (S1 rise 0.74 and 0.71, S7 rise 0.46 and 0.49, score above the 7.73 limit). T1 was not an eligible verdict, so no
  RL EXPLOITS label is claimed.
- Nothing here was rated by a person. The whole-building audit found searched buildings acceptable to the owner (19 of 20)
  even though their statistics drift, so the RL buildings may also look acceptable. That is untested.

## Limits

- One seed, 480 episodes per arm, myopic objective (no credit for later effects), pool of 64 during training and 512
  at generation.
- beta was fixed at 0.1 and not tuned. A larger beta might hold the policy, untested.
- The T0 gate was badly specified, see above.

## Stop

Per the stop rule, work stops here for the owner. Not started: a rater audit of the RL buildings, a larger KL beta, a
longer or non-myopic run.
