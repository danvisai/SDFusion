# RL-building human audit - results

*Scored 2026-11-02 against `rl-audit-preregistration.md` (commit ce81f98). One rater (the owner), 20 footprints, five
buildings each. Data: `rl-audit/` (answers, key, result).*

## Verdict: NON-DISCRIMINATING (nothing else is read)

The instrument check needed A(real) >= 0.70 and A(R0) <= A(real) - 0.30. The rater said "could be real" to 0.95 of real
buildings and 0.89 of the deliberately rough random-proposal control (a gap of 0.06). The audit cannot tell good from
bad buildings in this setup, so by the pre-registered rule none of the RL readings count.

## What the numbers were (descriptive only, not a verdict)

| arm | could be real (yes / yes+no) | picked best (of 20) |
|---|---|---|
| real | 0.95 (19/20) | 7 |
| P1 (imitation, no search) | 0.90 (18/20) | 8 |
| RL-A | 0.80 (16/20) | 0 |
| RL-B | 0.80 (16/20) | 3 |
| R0 (random) | 0.89 (16/18) | 2 |

- RL pooled 0.80 against P1 0.90: a gap of 0.10, which would have fallen in the INCONCLUSIVE band, but the gate was not
  eligible.
- No RL-A building was picked best; RL-B was picked 3 times. Real and P1 together took 15 of 20. That is the only
  visible lean against the RL buildings, and it is a preference, not a rejection.
- The random control was accepted as often as everything else. Footprint 17 was rejected in all five arms (the real
  building too), so a few footprints drive the "no" answers.
- Validator agreement: the best pick was the highest validator score on 3 of 20 footprints (chance 0.20). The AUC of the
  validator score for "could be real" (P1, RL-A, RL-B) was 0.30, below 0.5, from 10 "no" answers (2 P1, 4 RL-A, 4 RL-B); read it as weak,
  not as evidence the validator is anti-correlated.
- One answer was missing (footprint 13, building R0 was left unanswered, index c12); it is counted as not rated.

## What this says

- This is the second audit where the rater accepted buildings that the statistics call wrong, and the first where the
  rough control was accepted too. The renders and the yes/no question do not separate arms for this rater.
- The only signal is the best-pick question: RL buildings were chosen 3 of 20 times against 15 for real and P1. That is
  suggestive that the drifted buildings are less attractive, but it is ungated and has wide uncertainty.
- It does not show the RL buildings are fine, and it does not show the validator tracks taste.

## Limits

One rater who knew the RL result, 20 footprints, two fixed views, coarse blocks, one seed per RL arm.
No further step has been started. Per the stop rule, work stops here for the owner.
