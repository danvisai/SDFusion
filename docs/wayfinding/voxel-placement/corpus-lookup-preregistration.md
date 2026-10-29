# Corpus-lookup check of the validator pilot - pre-registration

*Written 2026-10-29, before any lookup score is computed. Effort [#186](https://github.com/danvisai/SDFusion/issues/186);
the "nearest-real-neighbour distance" signal from [#192](https://github.com/danvisai/SDFusion/issues/192). Proposed by
the owner after the human audit (`human-audit-results.md`) showed single-block judgements by a person carry no signal.*

## Question

"Can this state still become a building" has a data-side reading: **is the state contained in a real building?**
Does a plain lookup of that, with no learning, separate real next pieces from swapped pieces as well as the pilot's
model does, and does the model's score track it?

## Method

- **State**: footprint-free occupancy of the placed prefix plus the candidate block, on the 16^3 grid of 4-voxel
  cells (exact, since blocks are >= 4 and 4-aligned), in the ground- and corner-anchored frame.
- **Corpus**: the 24,000 *train* buildings of the pilot (disjoint from eval), rebuilt as 16^3 occupancy from their
  coarse pieces. Each building is used under the 8 symmetries of the vertical axis (4 rotations x mirror), so a
  state can match a building "transformed". Translation is not searched: the frame is already anchored.
- **Coverage** of a state S by a building B: |S and B| / |S|. Full containment means coverage = 1.
- **Scores** (higher = more building-like):
  - **L1** max coverage over all corpus buildings and symmetries;
  - **L2** log(1 + number of (building, symmetry) pairs with full containment).
- **States**: 20,000 prefixes drawn at random (seed 2) from eval prefixes that have a real piece and a first swap,
  as in the pilot's M1/M2; both candidates per prefix are scored. Eval buildings only.

## Metrics (same definitions as the pilot, on these states)

- **A1** ROC-AUC of real vs first swap, pooled, for L1 and for L2.
- **A2** paired accuracy (ties count half), for L1 and L2.
- **A3** the pilot model's (arm A, seed 0) M1 and M2 on the same states.
- **A4** Spearman correlation between the model's score and L1, and L2, over all scored candidates.

## Readings (descriptive; no route-level PASS/KILL)

- **Lookup explains the model**: max(A1 over L1, L2) >= A3 M1 - 0.03 and A4 >= 0.5 for the better score. The model's
  separation is largely "is this inside real buildings", which has an objective definition.
- **Model goes beyond lookup**: A3 M1 - max(A1) >= 0.05. Something other than corpus containment drives the
  model, either generalisation past the corpus or a shortcut. This check cannot say which.
- **Lookup is uninformative**: max(A1) < 0.55. A finite corpus cannot judge single-block states, and this route
  of validity needs larger units.
- Anything else: mixed, reported as is.

## Known limits recorded in advance

- A finite corpus has false negatives: a valid novel building has no real container. Coverage < 1 is not invalid.
- A one-block state is contained in almost any building, so L1 saturates at 1 and L2 may carry the signal. A
  swap is also a piece from a real building, so it is often contained somewhere. Expect a modest AUC.
- Containment ignores the footprint. The model sees the footprint, the lookup does not. A footprint-matched
  variant is a follow-up, not part of this check.
- Coarse blocks only, raw orientation (8 symmetries about the vertical axis only).
- Passing this does not show human agreement. It replaces a human judge with a data-side definition of validity.
