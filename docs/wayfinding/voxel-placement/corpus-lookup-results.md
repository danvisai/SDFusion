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

## Footprint-matched and volume-band variants (amendment run)

Pre-registered in the amendment (`5d78797`) before computing; `corpus-lookup-matched-results.json`;
`scripts/voxel_placement/corpus_lookup_matched.py`. Same 20,000 prefixes, K = 50 footprint-matched train buildings.

| score | M1 AUC | M2 paired acc |
|---|---|---|
| F1 fraction of matched buildings containing the state | 0.503 | 0.515 |
| F2 max coverage over matched buildings | 0.501 | 0.503 |
| V volume-band score (p95 - volume) / p95 | 0.500 | 0.491 |
| F1 x V-accept | 0.503 | 0.515 |
| pilot model, arm A | 0.823 | 0.810 |

Spearman of the model's score with F1 / F2 / V: -0.0005 / -0.0001 / -0.018.

Acceptance (real vs swap): V-accept 99.5% / 99.5%; F1 > 0 (some matched building contains it) 64.2% / 63.8%;
combined 64.1% / 63.7%.

**Reading (pre-registered branch: uninformative, best matched-lookup AUC 0.503 < 0.55).**

- The volume band is usable as designed: it accepts 99.5% of real states (gate was >= 90%), so it does not reject
  valid partial buildings. It also accepts 99.5% of swaps, so it separates nothing.
- Footprint matching does not help. About 36% of real states have no container among the 50 matched buildings
  (a finite corpus has false negatives), and the same share of swaps has none. Real and swapped states are equally
  "contained", so containment, matched or not, carries no real-vs-swap signal.
- The model's score is uncorrelated with every lookup score. Three independent data-side definitions of "can still
  become a building" (unconstrained containment, footprint-matched containment, volume band) all fail to
  reproduce what the model separates.
- Hypothesis, not tested here: swaps are legal pieces from real buildings, so mass-level fit is the same for real
  and swap. What differs is how the candidate relates to the prefix locally (contact and continuity). The pilot's
  baseline B1, which adds a count of prefix blocks touching the candidate, already lifted AUC from 0.665 (B0) to
  0.751, which fits this. The model's remaining gain to 0.823 is unexplained.
- Still open: human agreement (no usable human signal at the single-block unit) and whether the model's separation
  is a validity notion or a local-continuity cue.
