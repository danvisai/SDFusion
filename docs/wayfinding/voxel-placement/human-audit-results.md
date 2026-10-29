# Human audit of the validator pilot - results

*2026-10-29. Pre-registration: `human-audit-preregistration.md` (gates committed before any label). Scored model:
pilot arm A, seed 0. One rater (the owner). Answers and keys: `audit-answers/`.*

## Round 1 (yes/no): all "yes", INCONCLUSIVE

57 of 60 answered, every one "yes", including swaps the model scored lowest. Read as a finding: swapped pieces are
legal small edits a person counts as still-a-building, so the pilot's negatives are mostly valid in this sample.

## Round 2 (forced choice, 60 random pairs): FAIL by the pre-registered rule

| | value | 95% interval |
|---|---|---|
| H1 human accuracy (can't tell = half) | **0.442** | 0.325 to 0.558 |
| H2 model accuracy, same 60 pairs | 0.783 | 0.683 to 0.883 |
| H3 human-model agreement (decided pairs) | **0.345** | 0.224 to 0.474 |
| can't-tell share | 0.083 | |

Verdict: **FAIL** (H1 < 0.55): a person could not recover the real next piece from a swapped one, so the
pilot's model separation is **not confirmed as something a person can see**.

Pair outcomes (human pick / model pick): human real+model real 15, human swap+model real 27, human real+model swap 9,
human swap+model swap 4, human can't tell 5 (all pairs the model got right).

## What this does and does not say

- A person at chance (0.44, interval covers 0.5) is consistent with swaps being plausible alternatives. The model
  is at 0.78 on the same pairs. So whatever the model separates, it is not what this rater judged by eye from renders.
- The model is not shown to be wrong: real-vs-swap is a proxy and a swap can be as good as the real step. But the
  pilot's PASS (M1 0.822) now rests on a signal humans do not reproduce. It may be genuine corpus statistics a
  person cannot see, or a shortcut. These renders cannot tell which.
- Agreement below 0.5 (0.345) is not established as anti-correlation: the interval (0.22 to 0.47) is wide and mostly
  below 0.5, but n = 55 decided pairs from one rater.
- Exploratory, not pre-registered: candidate size does not explain it. The real piece is the same size as the swap in
  45 of 55 decided pairs, and human accuracy there was 0.47 vs the model's 0.78.
- Limits: one rater, 60 pairs, coarse 4+ voxel blocks, renders not an interactive viewer, the pink block's meaning
  depends on the rater's reading of the prefix. The rater's yes/no answers and pair picks are not blind to the
  fact that one option is real.

## Consequence for the route

The pilot passing does not by itself support using the validator as a placement reward: its agreement with this
human judge is not shown and the point estimate is below chance. Before relying on it, either collect more raters
and pairs, or test whether the model's separation survives controls that remove corpus-statistics shortcuts.
