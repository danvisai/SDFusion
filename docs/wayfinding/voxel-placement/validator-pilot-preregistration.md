# Validator pilot - pre-registration

*Written 2026-10-28, before any training step. Effort: [#186](https://github.com/danvisai/SDFusion/issues/186). Design
source: [#201](https://github.com/danvisai/SDFusion/issues/201) (cross-building-swap negatives, PU loss, model over the
placed-block list). Data source: [#199](https://github.com/danvisai/SDFusion/issues/199)'s generator.*

**Status of these gates.** The map's "success and kill gates for this route" are still unspecified. These are
**pilot** gates, drafted by the agent so the first training run is not judged after the fact. They are not
owner-signed and do not settle the route's gates. The owner may tighten or replace them; any change made after
the first scoring is recorded as a change, not edited in place.

## Question

Does a model over the placed-block list learn anything about "can this still become a building" beyond what a
context-free feature baseline already gets from the candidate piece's own size and position?

The pilot answers only that. It does not claim the validator is a usable reward, and it does not test against
human judgment (the #192 audit does not exist yet).

## Example construction

- **Pieces.** Aligned power-of-two blocks of size >= 4 (the "coarse, hand-placed" pass of #191/#193), in the
  building's ground- and corner-anchored frame. Support rule: ground, or a block directly below, or a lateral
  face neighbour. The order is a random legal frontier walk over the coarse set only; pieces unreachable
  under the coarse-only rule are dropped and their share is reported.
- **State.** Footprint mask + the placed prefix (list of x, y, z, size) + one candidate piece.
- **Positive.** The prefix plus the building's true next piece in the sampled order.
- **Negative (swap).** The same prefix plus a piece that a *different* real building placed at the same
  progress fraction, kept only if it is legal against the contract in this building's state (inside footprint,
  no overlap, supported). Up to 20 donor attempts; no legal donor means the example is skipped and counted.
- **Per building.** 16 prefixes, progress fraction uniform in [0.05, 0.95].
- **Populations.** Train: 24,000 buildings from `held_out == 0` ledger rows. Eval: 2,400 buildings from
  `held_out == 1` rows. Both stratified equally across the groups of >= 2,000 rows, seed 0. Train and eval building
  ids are asserted disjoint. Eval positives and negatives are generated once, with a fixed seed, and never
  regenerated after a model is scored.

## Arms

All arms share data, architecture and schedule. Only the loss differs.

| arm | loss | role |
|---|---|---|
| **A (primary)** | non-negative PU, assumed fraction of swaps that are actually valid theta = 0.10 | the only arm the verdict reads |
| B | plain BCE (theta = 0) | sensitivity |
| C | non-negative PU, theta = 0.30 | sensitivity |
| D | arm A with train labels shuffled | harness control |

theta is **not measured**. 0.10 is chosen a priori as "a minority of swaps are fine". Arms B and C are reported
and are never used to pick a winner after seeing results.

Schedule (fixed before any scoring): 6 epochs, batch 256, AdamW lr 3e-4 one-cycle, weight decay 0.01, bf16,
seed 0, final-epoch weights scored once; no checkpoint selection on eval.

Model: transformer encoder over [CLS, footprint tokens, prefix block tokens, candidate token], d=128, 4 layers,
4 heads, prefix capped at 512 blocks. Trained on the idle A100.

## Baselines (no learned prefix context)

- **B0** gradient-boosted trees on the candidate's own features: size, x, y, z relative to the footprint
  bbox, height above ground, progress fraction.
- **B1** B0 plus cheap context: prefix length, current top height, fraction of footprint covered, count of
  prefix blocks touching the candidate.

The reference baseline is whichever of B0 / B1 has the higher eval AUC. It is fit on the same train examples.

## Metrics (eval buildings only, one scoring)

- **M1** ROC-AUC of real-next vs swap candidates, pooled.
- **M2** paired accuracy: for the same prefix, score(real) > score(swap).
- **M3** top-1 among K=8: the true next piece against 7 legal swaps for the same prefix (chance 0.125).
- Per-group M1 reported for every group; no gate on it.

## Verdict clauses (arm A)

KILL clauses, any one failing kills the pilot:

- **K1** M1(A) < M1(reference baseline) + 0.02. The prefix context adds nothing a context-free feature does not.
- **K2** M1(A) < 0.60.
- **K3** harness control: arm D's M1 outside [0.48, 0.52]. A shuffled-label model that scores outside that
  band means the harness leaks the label, and every other number is void.

PASS clauses (all required, in addition to no KILL):

- **P1** M1(A) >= M1(reference baseline) + 0.05.
- **P2** M3(A) >= 0.25 (2x chance).
- **P3** share of train+eval examples skipped for lack of a legal donor <= 10%. A higher skip share means the
  negatives are an unrepresentative easy subset.

Verdicts: **KILL** (any K fails), **INCONCLUSIVE** (no K fails, a P fails), **PASS**.

## Known limits recorded in advance

- A swap negative can be a perfectly good building step. M1 has a ceiling below 1 for that reason, which is
  why the gates are modest and why the PU loss exists. The pilot cannot tell how far below.
- Passing says the model separates real steps from swapped steps. It does not say it matches a human's
  "can this still become a building" click. Only the #192 audit can say that.
- Coarse pass only (size >= 4). Fine blocks and the 5% of buildings the coarse-only rule cannot fully place
  are out of scope.
- One seed per arm. A gap of 0.02 AUC between arms is inside what a second seed might move; sensitivity arms
  are reported for direction only.
- Raw orientation, not straightened (#200: ground truth stays raw geometry; the pilot does not add the 8-way
  rotation augmentation).

## Record of changes before the first scoring

- Donor attempts per prefix raised 40 -> 200 after a smoke run (180 buildings) showed 14% of prefixes
  skipped for lack of a legal donor, above P3's 10% bar. Changed on generator behaviour alone; no model had
  been trained or scored.
- Eval group list is whatever held-out groups can supply the equal share (12 groups: Melbourne, SanFrancisco
  and Yarra are too small in the held-out slice and drop out). Train has 15.
