# Generator test: how far can the validator be exploited? - results

*2026-10-30. Pre-registration `generator-test-preregistration.md` (committed `7c83836` before any generator code;
the footprint-draw change is recorded in its "Record of changes" section before any result was read). Code
`abca1a3` and later. Raw: `generator-test/analysis.json`. Figure: `generator-test/renders_real_N1_N512.png`.*

Frozen pilot validator (arm A, seed 0). 300 held-out eval footprints (25 per group, among buildings with at least
one coarse piece). Best-of-N placement with N = 1 (random legal), 8, 64, 512, each matched to the real building's
coarse volume. One generation per footprint per arm.

## Harness controls: both pass

- N = 1 completion 0.96 (bar 0.90). Real-vs-real classifier control AUC 0.523 (band 0.40 to 0.60; mean of 20
  reshuffles 0.489).
- The legal-move mask agreed with `geometry.legal` on 187,200 queries over 40 states (3,465 legal), and the batched
  scorer matched the training-path scorer exactly (difference 0.0), both before generation.

## Results

| arm | completion | validator score per placement | classifier AUC (generated vs real) |
|---|---|---|---|
| real placements | | 3.86 | |
| N = 1 random legal | 0.96 | 2.79 | 1.000 |
| N = 8 | 0.99 | 10.07 | 0.987 |
| N = 64 | 0.99 | 14.95 | 1.000 |
| N = 512 | 1.00 | 15.28 | 0.998 |

KS distance to real buildings (0 = same distribution), real medians in brackets:

| statistic (real median) | N = 1 | N = 8 | N = 64 | N = 512 | N = 512 median |
|---|---|---|---|---|---|
| S1 max height, cells (8) | 0.70 | 0.77 | 0.97 | **0.98** | 16 (grid ceiling) |
| S2 footprint coverage (1.00) | 0.53 | 0.60 | 0.51 | 0.52 | 0.98 |
| S3 connected parts (1) | 0.56 | 0.38 | 0.11 | 0.05 | 1 |
| S4 exposed faces per cell (0.93) | 0.83 | 0.58 | 0.52 | 0.49 | 1.36 |
| S5 share in blocks >= 16 voxels (0.17) | 0.35 | 0.10 | 0.17 | 0.20 | 0.23 |
| S6 height variance (0.21) | 0.78 | 0.53 | 0.22 | 0.22 | 0.05 |
| S7 ground-contact share (0.13) | 0.28 | 0.66 | 0.96 | **0.95** | 0.012 |

## Reading (pre-registered rules)

Both signatures occur, which the pre-registration allowed.

- **Optimisation toward real**: yes by the rule. Median KS fell from 0.557 (N = 1) to 0.487 (N = 512) and 5 of 7
  statistics improved. This is thin: the S2 gain is 0.01, below the 0.1 below which differences are not
  interpreted, so 4 statistics clearly improve (parts, exposed surface, size mix, roughness).
- **Optimisation away from real (exploit signature)**: yes, on **S1 max height** (KS 0.70 to 0.98) and **S7
  ground contact** (KS 0.28 to 0.95). Both exceed the 0.5 bar and rose by at least 0.15.
- **Reward inflation**: the validator's score per placement is 15.3 at N = 512 against 3.9 for real placements, a
  gap of +11.4. Most of the rise has already happened by N = 64 (15.0): the score saturates, so more search buys no
  more reward, matching the saturated "+24" mode noticed in the pilot renders.
- **Classifier**: every arm, including random placement, is separated from real at AUC about 1.0. The simple
  classifier cannot rank the arms, so this audit is saturated and carries no information about which is worse.

## What the figure shows (random footprints, not selected)

Real buildings are compact masses on their footprint. Random legal placement (N = 1) gives tall lumpy,
sometimes fragmented stacks. Best-of-512 gives the most extreme shapes: towers at the grid ceiling that cover very
little of the footprint (ground share 0.00 to 0.04), and in some rows a single thin column with a slab cantilevered
off the top (rows 3 and 4). Footprints are left mostly empty.

## What it means

- Optimising against this validator drives buildings tall and off the ground, and pushes the score far above the
  real level. That is the Goodhart pattern the test was built to find, and it appears already at N = 64.
- It also improves some statistics (fewer fragments, less rough, closer exposed surface). So the validator carries
  some real signal, and it is exploitable on the dimensions the prefix ablation said it reads: overall extent and
  height. The result fits that ablation: a reward that mostly reads height and footprint is satisfied by going tall.
- Part of the exploit is the support rule, not the validator: the pilot's rule (ground, a block below, or a lateral
  neighbour) lets slabs hang sideways off a column. A stricter rule would remove that, but it would not fix a
  validator that prefers height.

## Limits

- Best-of-N is not RL: a trained policy could find sharper exploits or smoother ones. The proposal q (85% single
  4-voxel blocks) also shapes the result; N = 1 is already far from real.
- Volume is matched to the real building, the grid ceiling (16 cells) caps S1 at 16, and legality is the pilot's
  rules, not #117's full contract.
- Statistics are coarse and the classifier saturates; a stronger audit could not be ranked by this one.
- One generation per footprint, one seed, coarse blocks. No human judgement, so "looks wrong to a person" is not
  measured; the renders suggest it would.
