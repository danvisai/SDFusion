# Pairwise preference reward model - results

*2026-11-02. Scored exactly as in `preference-preregistration.md` (commit 197e2be, written before the fit). Agent-run, one
rater, not owner-signed.*

## Verdict: PREFERENCE MODEL LEARNS (E0 and E1 both pass), narrowly and on very little data

Labels: 40 cards, 38 with a pick, giving 134 pairs from 38 footprints. Held-out accuracy, 10-fold, footprints held out together:

| ranker | correct | accuracy | Wilson 95% |
|---|---|---|---|
| learned Bradley-Terry (S1 to S8 + validator score) | 85 / 134 | 0.634 | 0.550 to 0.711 |
| validator score alone | 67 / 134 | 0.500 | 0.417 to 0.583 |
| "prefer the lower building" | 71 / 134 | 0.530 | 0.446 to 0.612 |

- **E0** (lower bound above 0.50): 0.550, passes.
- **E1** (beats the validator alone by 0.10): 0.134, passes.
- Pairs from one card share a footprint and are not independent, so the Wilson interval is too narrow. A bootstrap over
  footprints (leave-one-footprint-out, 38 footprints) gives 0.627 with 95% interval 0.518 to 0.732. Still above 0.50, but
  the lower edge is 0.02 above chance. Treat this as weak evidence.

## What it learned

Standardised weights: validator score +1.20, exposed faces +0.86, ground contact +0.69, components +0.52, coverage +0.29;
max height -0.66, unsupported-below -0.44, height variance -0.38, large-block share -0.19. So the rater's picks lean to
buildings that touch the ground, are not tall and are not floating, and the validator score helps only in combination
with those. On its own the validator score is at chance (0.50), matching the earlier agreement count (3 of 20).

## Search is not tested, and the in-sample hint is not reassuring

In-sample mean reward by arm: real 3.43, P1 3.27, P512 3.20, RL-B 2.81, RL-A 2.55, R0 2.22. The searched arm P512 is
scored almost as high as P1 and real. It appears only on the 20 wb cards, and the model never saw the height-ceiling
buildings from the scale-up (v2 best-of-512), so this says nothing yet about whether the learned reward resists search.
That test (best-of-N under this reward, then S1 and S7 against real) is the next gate and is not run.

## Limits

One rater who rated most buildings "could be real" (0.80 to 0.95). About 134 non-independent pairs. A 9-feature linear
model, not a network over blocks, and it cannot represent anything the features omit. Labels come only from five arms
of one pilot. No dedicated pairwise forced-choice set exists; the rater's picks from five buildings are the only
comparisons. Files: `preference/preference_result.json`; model weights in `vp_data/preference/` (outside git).
