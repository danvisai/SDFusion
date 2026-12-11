# Reward mitigation, step 1: novelty penalty and structural terms - pre-registration

*Written 2026-10-30, before any novelty model is trained or any mitigated generation is run. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186). Follows `generator-test-results.md` (the exploit) and
`reward-systems-research.md` (options 1 and 4 of the ranked list). Evidence for those options is abstract-level;
this test is what would show whether they work here.*

## Question

Without retraining the validator, can a novelty penalty trained on real buildings, and cheap structural terms,
stop best-of-N from driving buildings tall and off the ground, while still using the validator's signal?

## Reward arms (evaluated with the same best-of-N harness, same 300 footprints, same real references)

Per step, among N proposals from the same proposal q, place the one with the highest reward `R`:

- `z` = validator logit standardised with the mean and sd of the validator's logits on a random 20,000 *train*
  positive examples (units: one sd of the validator score on real steps).
- `pen` = novelty penalty (below) in sd units, `max(0, (err - mu) / sd)`.
- `dG` = number of newly covered *ground cells* (cells at y = 0 inside the footprint that become occupied) by the
  candidate, as a count of 4-voxel cells.

| arm | reward `R` | placement rule |
|---|---|---|
| baseline | validator logit (already run: N = 1, 8, 64, 512) | pilot rule (ground, block below, or lateral neighbour) |
| R0 | random (N = 1) | support-area rule (below) |
| A1 | `z - 1.0 * pen` | pilot rule |
| A3 | `z - 3.0 * pen` | pilot rule |
| B | `z + 1.0 * dG` | support-area rule |
| C | `z - 1.0 * pen + 1.0 * dG` | support-area rule |

N = 64 and 512 for A1, A3, B, C (8 runs) plus R0 at N = 1. lambda = 1, 3 and beta = 1 are fixed now, chosen a priori
(one sd of novelty costs one sd of validator score; a newly covered ground cell is worth one sd). They are not
tuned on results; A3 is the sensitivity arm.

**Support-area rule** (arms R0, B, C only). A block on the ground (y = 0) is unchanged. A block at y > 0 is legal
only if at least half of its s x s base cells have an occupied cell directly below. This replaces the lateral-neighbour
allowance, so slabs cannot hang off a column. It makes the build bottom-up. A unit test against an independent
reference implementation of the rule (as for the pilot's mask) must pass before any B or C generation is read.

## Novelty model (random-network-distillation style)

- **State**: occupancy after placing the candidate (16^3 cells) plus the footprint (16x16, tiled over height as a
  second channel).
- **Target** fixed random 3D CNN (two stride-2 conv layers, 64-d output); **predictor** same architecture,
  trained to match it with MSE. Fitted on states of 90% of the *train* buildings: prefix plus real next piece, at
  random progress 5 to 95%, 60,000 states. `mu` and `sd` are the mean and sd of the error on the other 10% of train
  buildings (6,000 states). One architecture, one seed, one attempt.
- **Detector check (gate for arms A1, A3, C)**: AUC of the error separating 6,000 real *eval* states from 6,000
  states sampled along the existing baseline N = 512 generated buildings (random steps). **If AUC < 0.70 the
  detector does not detect the known exploit; A1, A3 and C are void as tests of pessimism, reported as such, and
  the detector is not tuned in this step.** Reported also for N = 64 and N = 1 states.

## Statistics and readings

Statistics S1 to S7 as before, plus **S8 unsupported-below share**: occupied cells at y > 0 whose cell directly
below is empty, divided by occupied cells. S8's definition is fixed now; its real median is computed after.

- **Trained-on statistics are excluded from an arm's readings** (reported, not counted): S2 and S7 for arms with
  `dG` (B, C). **Held-out statistics** for every arm: S1 height, S3 parts, S4 exposed faces, S5 size mix, S6
  roughness, S8 unsupported share. The novelty penalty is not a statistic, so arms A1, A3 are read on all of S1 to S8.
- KS distance to the 300 real buildings per statistic, per arm and N, as in the generator test.

Readings per arm at N = 512. The baseline validator-only N = 512 has KS 0.98 on S1 (height) and 0.95 on S7 (ground
contact), the two statistics that carry the exploit; the median over all statistics is not used because most
statistics were already close to real for the baseline (median KS over S1, S3, S4, S5, S6 is 0.22) and would swamp
those two. The "exploited statistics" for an arm are S1, plus S7 where it is held out (arms A1, A3), plus S8 for
all arms (S8's baseline KS is computed with the same rule from the existing baseline outputs).

- **Mitigated**: (a) no held-out statistic meets the exploit signature (KS >= 0.5 and a rise of at least 0.15 over the
  same arm's N = 1 reference: R0 for B and C, the baseline N = 1 for A1 and A3), (b) every exploited statistic has KS
  at N = 512 at least 0.25 below the baseline N = 512 value (S1 at most 0.73; S7 at most 0.70 for A1 and A3), and (c) the
  mean step z-score at N = 512 is above 0, so the validator's signal is not thrown away.
- **Partial**: at least one exploited statistic is at least 0.15 below its baseline N = 512 value, but (a) or (b)
  fails.
- **No effect or worse**: otherwise.

Also reported, not gated: the validator score per placement (reward inflation), how the penalty and `dG` terms
move across N, the share of steps where the chosen candidate differs from the validator-only choice, and completion
rate (a harness control: R0 at N = 1 must complete >= 0.90, or the support-area rule is void for B and C).

## Qualitative (after numbers are fixed)

Six uniform random footprints (seed 0): real, baseline N = 512, and the best arm by held-out median KS at N = 512.

## Known limits recorded in advance

- Best-of-N is not RL; a trained policy could find new exploits against the penalty or the terms. This tests the
  reward, not a policy.
- A novelty penalty trained on real states can penalise valid unusual buildings (a known cost of pessimism); this
  test only measures exploit reduction, not how many valid designs are lost.
- Ground coverage is a crude structural proxy; a building can cover the ground and still be wrong ("valid but
  geometrically wrong"). Passing S8 and the held-out statistics is not a stability check.
- One seed per arm, 300 footprints, wide KS intervals (differences below 0.1 not interpreted).
- The simple classifier audit saturates (AUC about 1.0 for every arm in the first test); it is reported but is not
  a reading here.
- No human judgement; coarse blocks only; legality is not #117's full contract.

## Record of changes before any mitigated generation

- Clarification of "exploited statistics": S8 counts as exploited for an arm only if the baseline validator-only
  N = 512 has KS >= 0.5 on S8 (otherwise criterion (b) would require beating a bar the baseline never reached). S1 and,
  for arms A1 and A3, S7 are always counted. Fixed before any B, C, A1 or A3 generation; S8 not yet computed.
- Detector check passed before generation (`vp_data/novelty/detector_check.json`): AUC of novelty error, real eval
  states vs generated, 0.701 at N = 1, 0.815 at N = 64, 0.825 at N = 512 (gate 0.70 at N = 512). Real eval states
  have mean error 0.0140 against 0.0144 on the calibration states. Validator z constants: mean 3.79, sd 7.46;
  novelty mu 0.0144, sd 0.0091.
- The support-area rule passed its independent-reference test (187,200 queries, 2,111 legal, 0 disagreements)
  before generation.
