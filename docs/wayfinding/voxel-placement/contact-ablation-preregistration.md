# Contact ablation of the validator pilot - pre-registration

*Written 2026-10-29, before any ablated model is trained or scored. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186). Follows `corpus-lookup-results.md`, where three data-side
definitions of validity failed to reproduce the model's separation.*

## Question

Is the pilot model's separation of real from swapped steps mostly **how the candidate touches the blocks next to
it** (contact / continuity), or something wider? Evidence so far: baseline B0 (candidate features only) 0.665 AUC,
B1 (adds, among other context, a count of prefix blocks touching the candidate) 0.751, model 0.822. That fits a
contact story but does not isolate it.

## Arms (all: the pilot's arm A loss theta = 0.10, seed 0, same data, architecture, schedule and single final scoring)

- **Full** (already run, not rerun): M1 0.8225 (seed 0), 0.8216 (seed 1).
- **X1 face-masked**: before the model sees a state, delete from the prefix every block that shares a
  positive-area face with the candidate (any of the 6 faces). Applied to train and eval.
- **X2 neighbourhood-masked**: delete every prefix block whose box intersects the candidate's box grown by 4
  voxels (one coarse cell) on every side. Applied to train and eval. X2 is the primary arm: it removes face, edge
  and corner neighbours, so the model cannot read contact from adjacent blocks and cannot cheaply read it from a hole of
  exactly face-contact shape.
- **T test-time-only**: the full model scored on X2-masked eval states, no retraining. Reported as a secondary,
  because it is out of distribution for that model.
- The footprint, the candidate and the rest of the prefix are untouched. The model could still infer a gap from
  the absence of blocks; that residual is a limit, recorded below.

## CPU baselines (feature extraction as in `baselines.py`, same train subsample, same eval)

- **B1-no-touch**: B0 + prefix length, current top height, footprint coverage (B1 without the touch count).
- **B0+touch**: B0 + the touch fraction only.
Together with B0 and B1 these say how much of B1's gain is contact vs other context.

## Metrics

M1 pooled AUC, M2 paired accuracy, M3 top-1 of 8, on the same eval prefixes as the pilot (37,114).
Retained share of the model's gain over B0: `r = (M1_arm - 0.665) / (0.8225 - 0.665)`.

## Readings (descriptive; no route-level PASS/KILL)

Read on X2 (primary); X1 and T reported alongside.

- **Contact-driven**: r <= 0.35 (X2 M1 <= 0.720). Most of what the validator learned is local contact.
- **Not contact-driven**: r >= 0.75 (X2 M1 >= 0.783). Wider context carries the signal.
- **Mixed**: in between.
- Seed noise in the pilot is about 0.001 AUC, so a difference of 0.01 or more between arms is treated as real; one
  seed per ablation arm.

## Limits recorded in advance

- Masking removes information but the model can infer an empty cell near the candidate from missing coordinates.
  X2's wider mask reduces that; it does not remove it. A low X2 score is a floor on the contact share, not an exact one.
- A swap and a real piece differ in more than contact (size, height, position). This arm isolates contact only
  from the prefix side.
- One seed, coarse blocks, raw orientation. Nothing here measures human agreement.

## Clarification before any training (2026-10-29)

"Intersects the candidate's box grown by 4 voxels" means **closed** boxes: a prefix block whose gap to the candidate
is at most 4 voxels (up to one empty coarse cell) is removed, in addition to face, edge and corner contacts. With
4-aligned blocks, an open test would have removed nothing beyond edge and corner contacts, defeating the arm. Found
by a unit test of the mask (`test_mask.py`) before any model was trained.
