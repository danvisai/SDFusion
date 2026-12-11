# Human audit of the validator pilot - pre-registration

*Written 2026-10-29, before any human label exists. Effort [#186](https://github.com/danvisai/SDFusion/issues/186);
audit idea from [#192](https://github.com/danvisai/SDFusion/issues/192). Scored model: pilot arm A, seed 0
(`validator-pilot-results.md`).*

**Status.** Gates are agent-drafted, not owner-signed, same as the pilot's. #192 leaves the audit threshold to a
gates ticket that does not exist; these numbers stand in for it.

## Question

Does the validator's score agree with a person's answer to "could this still become a building?" The pilot only
showed it separates real steps from swapped steps, and a swap can be a fine step.

## Instrument

- 60 states (footprint + placed blocks + one candidate block), one per building, all from the held-out eval set
  the pilot scored. Buildings need at least 6 placed blocks.
- Three strata of 20, random draws with seed 0:
  - **real**: the building's true next piece;
  - **swap-high**: a swap whose arm-A score is in the top quarter of all eval swap scores;
  - **swap-low**: a swap whose score is in the bottom quarter.
- Shown in shuffled order, with the same neutral colours for every case. The rater is not told the stratum or the
  model score. Answers: yes / no / unsure. Two camera views per case.
- Rater: the owner, one person. No second rater, so no inter-rater agreement.

## Metrics

- **H1** AUC of the model score against the human answer (yes = 1, no = 0, unsure dropped), pooled over all 60.
- **H2** human yes-rate on the real stratum.
- **H3** human yes-rate on swap-high minus yes-rate on swap-low.
- Bootstrap 95% intervals over cases for each. Unsure share reported.

## Verdict

- **PASS**: H1 >= 0.65 and H3 >= 0.20 and H2 >= 0.70.
- **FAIL**: H1 < 0.55, meaning the score carries no human-visible signal.
- **INCONCLUSIVE**: anything else.

## Limits recorded in advance

- 60 cases give wide intervals; an H1 of 0.65 has a 95% interval of roughly +-0.15. A PASS or FAIL near a bar is weak.
- A "yes" on a swap is evidence the swap was a fine step (label noise in the pilot), not evidence against the model.
- One rater, coarse blocks only, and the rater sees renders, not an interactive model.
- This does not test generation or use as a reward.

## Round 1 result (2026-10-29): all "yes"

The owner labelled 57 of 60 cases (33, 46, 55 unanswered) and answered "yes" to every one, including the swaps the
model scored lowest. Answers and key: `audit-answers/round1_*.json`.

- H1 cannot be computed (no "no" to rank against); H2 = 100%; H3 = 0. By the rule above: INCONCLUSIVE.
- **Reading (owner's, accepted).** This is a finding, not an instrument failure. The swapped pieces are legal, small
  edits that a human counts as still-a-building, i.e. the same building with an architectural variation. In this
  sample the pilot's negatives are mostly valid, so the "valid share of swaps" is far above the pilot's assumed
  theta = 0.10 (arm C, theta = 0.30, was not better, so the loss variant was not the fix). A yes/no question
  cannot separate real from swapped steps; whether the model's lead over baselines comes from anything a person
  sees is still open.
- Caveat: 57 yes of 57 bounds the invalid-swap share below about 5% (95% upper bound, rule of three) for the swaps
  sampled here, which were drawn from the top and bottom score quarters only.

## Round 2 (amendment, written before any pair is shown): forced choice

Question: given the same prefix and two candidate blocks, which one is the building's actual next piece? Answer A,
B or "can't tell". This is the pilot's M2 asked of a person, so human and model are scored on identical pairs.

- 60 pairs, one per building, buildings not used in round 1, at least 6 placed blocks, uniformly random draws
  (seed 1). Each pair is a real next piece and the prefix's first swap, as in M2. Position of the real piece (A or
  B) is randomised. The rater sees no scores and no strata.
- "Can't tell" counts as half a correct answer for accuracy and is dropped for agreement.
- **H1** human accuracy. **H2** the model's (arm A, seed 0) accuracy on the same 60 pairs. **H3** share of pairs
  where the human's choice equals the model's choice (can't-tell dropped). Chance is 0.5. Bootstrap 95% intervals.
- **PASS**: H1 >= 0.63 (about p < 0.05 against chance at n = 60), H2 >= 0.70 and H3 >= 0.70: a person can recover
  real steps and the model's choices line up with theirs.
- **FAIL (not human-verifiable)**: H1 < 0.55: a person cannot tell the real step from a swap, so the model's
  separation is not something this test can confirm as meaningful to humans.
- **INCONCLUSIVE**: otherwise.
- Limits: one rater, 60 pairs (wide intervals), real vs swap is again a proxy since the swap can be a fine step, so
  human accuracy has a ceiling below 1 too. Post-hoc splits (e.g. by model margin) are exploratory.
