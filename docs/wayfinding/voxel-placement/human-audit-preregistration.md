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
