# Pairwise preference reward model - pre-registration

*2026-11-02. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed.
Written before the model is fit. Method background: `human-preference-research.md`.*

## What labels exist

There is no dedicated pairwise-comparison set from the owner. The labels that exist are the "which looks best?" picks on
the two whole-building audits (wb: real, P1, P512, R0; rl: real, P1, RL-A, RL-B, R0), 20 footprints each. A pick is read
as "the picked building beats each other building on the card". Cards answered "can't pick" give no pairs.
The earlier 60-pair per-piece audit is not used (human accuracy 0.44 there, so those labels carry no usable signal).

## Model

Bradley-Terry on the difference of whole-building features: P(a beats b) = sigmoid(theta . (x_a - x_b)). Features: the
eight shape statistics S1 to S8 and the frozen validator's score per placement. Standardised, L2 (C = 1), no intercept.
A linear model is the only size the label count supports. It is not a network over blocks.

## Test

10-fold cross-validation, all pairs of a footprint held out together (seed 0). Accuracy is held-out pairs ranked in the
owner's order, with a Wilson 95% interval.

- **E0 (learnable):** lower bound of the learned model's held-out accuracy is above 0.50.
- **E1 (adds to the validator):** learned accuracy exceeds the validator-score-only accuracy on the same pairs by at least 0.10.

Verdicts: PREFERENCES NOT LEARNABLE FROM THESE LABELS (E0 fails) / NO BETTER THAN THE VALIDATOR (E0 passes, E1 fails) /
PREFERENCE MODEL LEARNS (both pass). Also recorded, not gated: accuracy of "prefer the lower building", the fitted
weights, and the in-sample mean reward by arm.

## Limits stated in advance

One rater, about 135 pairs from 40 footprints, pairs within a card are not independent (the interval is too narrow if
anything), a lenient rater whose picks may follow height or coverage. A pass would mean only that the picks are
predictable from these features. It would not show the model resists search: that is a separate test on a search
arm and is not run here.

## Stop rule

After scoring, work stops for the owner. No policy is trained against this model.
