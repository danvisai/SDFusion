# Corpus-lookup check of the validator pilot - results

*2026-10-29. Pre-registration: `corpus-lookup-preregistration.md` (committed `078f474` before any score).
Raw numbers: `corpus-lookup-results.json`. Script: `scripts/voxel_placement/corpus_lookup.py`.*

20,000 eval prefixes (real next piece vs first swap), scored against 24,000 train buildings x 8 vertical-axis
symmetries (192,000 occupancy grids, 16^3).

| score | M1 AUC | M2 paired acc |
|---|---|---|
| L1 max coverage | 0.500 | 0.500 |
| L2 log(1 + full containments) | 0.503 | 0.551 |
| pilot model, arm A (same states) | 0.823 | 0.810 |

Spearman of the model's score with L1: -0.004, with L2: -0.014.
Share of states fully contained in some corpus building: real 99.9%, swap 99.8%.

## Reading (pre-registered branch: "lookup is uninformative", max AUC < 0.55)

- Containment in the corpus, as defined here, does not separate real from swapped states at all. Almost every
  state, real or swapped, fits inside some building out of 192,000 symmetric copies, so the lookup has nothing to
  rank. L2's M2 of 0.551 comes from ties counted as half, not from a real ordering (its AUC is 0.503).
- The model's score is uncorrelated with the lookup (about 0). Whatever the model learned, it is not "this fits
  inside a real building" at this resolution.
- So this check says nothing yet about whether the model's separation means validity. It shows this particular
  data-side definition is too permissive. The recorded limit applies: containment ignores the footprint, and a
  state of a few blocks is contained almost anywhere.

## What it does not show

- It does not show the model is a shortcut. It only shows the model is not a containment lookup.
- It does not test footprint-matched containment, larger units (whole stacks), or tighter containment (fraction of a
  building's volume the state explains), which are the variants most likely to bite.
