# Contact ablation of the validator pilot - results

*2026-10-29. Pre-registration `contact-ablation-preregistration.md` (committed `4a2de7c` before any ablated model;
the closed-box clarification for the near mask was committed before any training). Raw: `contact-ablation/`.
Same eval (37,114 prefixes), arm A loss, seed 0, one scoring per arm.*

| arm | M1 AUC | M2 | M3 top-1 of 8 | share of gain over B0 kept |
|---|---|---|---|---|
| full model (pilot, seed 0) | 0.8225 | 0.810 | 0.422 | 100% |
| X1 face-masked, retrained | 0.8155 | 0.802 | 0.416 | 95% |
| **X2 neighbourhood-masked, retrained (primary)** | **0.7995** | 0.785 | 0.397 | **85%** |
| T full model on face-masked eval (no retrain) | 0.809 | 0.796 | 0.410 | |
| T full model on near-masked eval (no retrain) | 0.753 | 0.746 | 0.363 | |
| B1 (CPU, with touch + context) | 0.751 | | 0.359 | |
| B1 without the touch count (CPU) | 0.720 | 0.714 | 0.327 | |
| B0 plus the touch fraction only (CPU) | 0.723 | 0.725 | 0.352 | |
| B0 (candidate features only, CPU) | 0.665 | | | |

Gain kept = (M1 - 0.665) / (0.8225 - 0.665).

## Reading (pre-registered rule, on X2): NOT contact-driven

X2 keeps 85% of the model's gain over B0, above the 75% bar for "not contact-driven" (and far above the 35%
ceiling for "contact-driven"). Removing every block within one empty coarse cell of the candidate, and retraining,
costs only 0.023 AUC. My earlier guess that the validator was mostly a contact / continuity detector is **not
supported**: it was wrong.

- **Retraining matters.** Scoring the unchanged model on near-masked states drops it to 0.753 (the secondary,
  out-of-distribution reading, which would have suggested a contact story). A model trained without neighbours
  recovers to 0.7995, so the signal is available elsewhere in the state.
- **The CPU baselines say contact is not the whole of B1's gain either.** Touch alone adds 0.058 over B0 and the
  other context (prefix length, top height, footprint coverage) alone adds 0.055; together 0.086. They overlap.
- What carries the rest (0.80 vs B0 0.665) is not identified. Candidates, all untested: how the candidate sits
  against the whole prefix's extent or height profile, how much of the footprint is built, or the candidate's
  position relative to the footprint, read at a scale larger than one cell.

## Limits

- The masked model can still infer a gap from missing coordinates. X2's wide mask reduces this but does not
  remove it, so 0.7995 is a ceiling on what survives, not a measurement of contact-free signal.
- One seed per ablation arm; pilot seed noise is about 0.001, so the 0.023 and 0.007 drops are real, but the
  arm-to-arm detail below about 0.01 is not interpretable.
- Real-vs-swap is still a proxy and human agreement is still unmeasured.

## What it changes

The "it only learned contact, so a generator would just stack touching blocks" worry is not borne out by this
test. It also is not cleared: what the validator uses beyond contact is unknown, so the reward-hacking risk
(#192) is still open.
