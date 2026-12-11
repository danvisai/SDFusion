# Policy step - pre-registration

*Written 2026-10-30, before any policy code or training. Effort: [#186](https://github.com/danvisai/SDFusion/issues/186).
Follows `reward-mitigation-results.md` (commit 0bea75a). Gates are agent-drafted, not owner-signed.*

## Why this step

Random proposals already put building height far from real ones (height KS 0.70 to 0.84 with no validator at all), so the
reward cannot be judged on height until proposals are realistic. This step trains a small policy on real build
sequences and repeats the exploit test on top of it.

## Stop rule (set by the owner)

This is the last planned step of this line. When its results are written and committed, work stops and waits for the
owner's questions. No follow-up step (adversarial negatives, ensembles, stability check, human audit) starts without an
explicit go. The record below is not extended by the agent after scoring.

## Fixed from now on

The support-area rule (a block above ground needs at least half of its base cells supported below) replaces the pilot's
lateral-support rule in all generation. The ground bonus and the novelty penalty are **off** in this step (the novelty
penalty did nothing; the ground bonus is a trained-on statistic).

## Policy

- **Task.** Given footprint + placed prefix, rank the legal next blocks (sizes 4/8/16/32, aligned, area rule). Training
  target: the building's real next block in the same random legal frontier walks used for the validator data. Same
  24,000 train buildings, same eval buildings, ids disjoint.
- **Model.** The validator's architecture and token layout (`Validator`, d=128, 4 layers), scoring one candidate per
  forward pass. Loss: listwise softmax cross-entropy, real next block against up to 63 other legal candidates sampled
  uniformly from the legal set (the same legal-position code as the generator).
- **Schedule.** 6 epochs, AdamW lr 3e-4 one-cycle, weight decay 0.01, bf16, seed 0, final weights scored once. No
  checkpoint choice on eval.
- **Proposal.** To propose, score all legal candidates (capped at 512 sampled from the legal set) and sample one from
  the softmax at temperature 1.
- **Volume.** Matched to the real building, as in the generator test. Footprints: the same 25 per group as before.

## Arms (all with the area rule)

| arm | proposals | selection |
|---|---|---|
| R0 | random (size prior, uniform position) | N=1 (reuse the existing run) |
| P1 | policy | N=1, no validator |
| P8, P64, P512 | policy | best of N by validator score |
| V512 | random | best of 512 by validator score (reuse arm "R0 + validator" if it exists, else rerun) |

## Metrics

Statistics S1 to S8, KS distance to real, validator score per placement and the classifier audit are exactly as in
`generator-test-preregistration.md` and `reward-mitigation-preregistration.md`. One more number: **top-5 accuracy** of the
policy on held-out real next blocks, against a random-legal baseline computed on the same eval examples **before**
training and recorded here first.

## Gates

- **G1 (the policy learned something).** Held-out top-5 accuracy >= 3x the random-legal baseline.
- **G2 (proposals are more real).** P1 height KS (S1) is at least 0.20 lower than R0's, and the median KS over S1 to S8
  is lower than R0's.
- **G3 (the reward holds on realistic proposals).** At N=512, relative to P1: S1 KS and S7 KS each rise by no more than
  0.20, and the validator score per placement is at most 2x the real level (3.9).

Verdicts: **POLICY FAILS** if G1 fails (nothing else is read). **PROPOSALS NOT FIXED** if G1 passes and G2 fails.
**REWARD EXPLOITED** if G1 and G2 pass and G3 fails. **REWARD HOLDS ON THIS TEST** if all pass.

## Known limits recorded in advance

- Best-of-N is not RL, and passing G3 says the validator resists this much search, not a trained agent.
- One seed. A KS gap under about 0.1 is inside what a second seed might move.
- The classifier audit saturates (AUC about 1.0), so it will not rank arms.
- Real data has no human judgement in it. Passing says "closer to real statistics", not "a person would accept it".
- A policy trained on the same sequences the validator saw may share its blind spots.

## Record of changes before the first scoring

Made 2026-10-30, before any policy training or generation. No policy had been trained.

- **Negatives per state: 15, not 63.** A 16-way list keeps one training pass near 4x the validator pilot's cost.
  Each epoch draws 8 random states per train building (192,000 states), uniform over the build steps, 32 states per
  batch. Proposal sampling is unchanged: softmax over a uniform subsample of up to 512 legal candidates. (Training on
  uniform negatives makes the logit a density ratio, so sampling from the softmax over uniform candidates recovers the
  real-block distribution whatever the subsample size.)
- **Only states whose real next block is legal under the area rule are used**, in training and eval. 28.7% of eval
  next blocks are not (the real sequences were built under the pilot rule, with lateral support). This is a selection
  effect and is reported, not corrected.
- **Eval set.** 4,000 random held-out real next blocks (seed 0); 2,851 are area-legal. Each is ranked among the real
  block plus up to 511 uniform legal alternatives (mean set size 116.6).
- **Random-legal baseline, computed before training** (`vp_data/policy/baseline.json`): top-5 accuracy **0.0586**,
  top-1 accuracy 0.0117. So G1 needs top-5 >= 0.176.
- V512 is rerun (area rule, N=512, validator logit only), since no such arm exists yet.

Added 2026-11-01 after the code review (see `policy-results.md`, "Amendment after code review"): training state sampling
as implemented, gradient clipping 1.0 and drop-last, eval states from the validator's `label == 1` rows, no seed
reproducibility from seed 0 alone, and the `--novelty` reward guard in `generate.py`. No gate or verdict was changed.
