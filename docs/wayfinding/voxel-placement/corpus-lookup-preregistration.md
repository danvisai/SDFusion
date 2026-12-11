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

## Amendment (2026-10-29, after the first result, before any matched score): footprint-matched variants

First result (`corpus-lookup-results.md`): unconstrained containment is uninformative (AUC 0.50; 99.8% of states
fit somewhere). Two variants, both defined here before they are computed.

**Matching.** For each eval prefix, take its footprint reduced to 16x16 (any height). Against every train building
under each of the 8 symmetries (footprints transform with the building), compute footprint IoU, keep each
building's best symmetry, and take the **K = 50 best-matching buildings**. Both candidates of a prefix share the
same matched set. K is fixed a priori.

**F: footprint-matched containment.** F1 = fraction of the K matched buildings (at their matched symmetry) that
fully contain the state; F2 = max coverage over the K.

**V: a volume band, not a single ratio.** A state's volume is a lower bound on the building's final volume, and a
valid building can be denser on top, so no lower limit and no "expected volume at this progress" is imposed.
The accepted range is the **empirical range of final volumes of the K matched buildings: [p5, p95]**. A state is
accepted if its volume is at most the p95 (more can still be added up to the band; the lower end cannot reject a
partial state). V-score = (p95 - volume) / p95, V-accept = volume <= p95.

**C (combined).** C-accept = F1 > 0 and V-accept.

### Metrics

- Pooled AUC and paired accuracy (ties half) of real vs first swap for F1, F2, V-score, and AUC for F1 x V-accept.
- Model (arm A, seed 0) AUC on the same states; Spearman of the model's score with F1, F2, V-score.
- **Real-state acceptance**: share of *real* states with V-accept, with F1 > 0, and C-accept. The band is judged
  usable only if real acceptance is at least **0.90** for V-accept; below that the band is too tight and says
  nothing. F1 > 0 acceptance of real states is reported, not gated (a finite corpus has false negatives).
- Swap acceptance rates for the same three.

### Readings (descriptive)

- **Matched lookup explains the model**: best matched-lookup AUC >= model AUC - 0.03 and Spearman >= 0.5.
- **Model goes beyond matched lookup**: model AUC - best matched-lookup AUC >= 0.05.
- **Uninformative**: best matched-lookup AUC < 0.55.
- Otherwise mixed.

### Limits

- A swap's block is often small, so V-score may separate real from swap by candidate size alone. Candidate size is
  already a feature in the pilot's baseline B0 (AUC 0.665), so V's AUC is compared with that, not with chance.
- K = 50, [p5, p95] and the 16x16 footprint are untuned choices. No variant is picked after seeing results.
- Still coarse blocks, vertical-axis symmetries only, and no human agreement.
