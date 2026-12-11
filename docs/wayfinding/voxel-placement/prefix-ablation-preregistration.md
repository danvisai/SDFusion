# Prefix ablation of the validator pilot - pre-registration

*Written 2026-10-29, before any prefix-ablated model is trained. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186). Follows `contact-ablation-results.md`: removing neighbours of
the candidate cost only 0.023 AUC, so the signal is not mostly local contact and something wider carries it.*

## Question

Where does the validator's signal live: in the **footprint and the candidate alone**, in the **prefix's overall
height profile**, or in the **detailed layout of the placed blocks**?

## Arms (arm A loss, theta = 0.10, seed 0, same data, schedule, one scoring; retrained, not test-time masked)

- **P0 no prefix**: the placed blocks are removed entirely. The model sees the footprint and the candidate only.
- **P1 height profile only**: no placed-block list, but the footprint input gets a second channel: the prefix's
  height map on the 64x64 grid (per column, the highest top of any placed block, divided by 64; the candidate is not
  included; computed from the whole prefix, not capped at 512 blocks). The model sees where and how high the prefix
  stands, not its layout.
- Full model (0.8225, seed 0), X2 neighbourhood-masked (0.7995) and the CPU baselines (B0 0.665, B1 0.751) are the
  already-run comparators.

## Metrics

M1 pooled AUC, M2, M3 on the pilot's eval prefixes (37,114). Gain kept `r = (M1 - 0.665) / (0.8225 - 0.665)`, where
0.665 is B0 (candidate-only features).

## Readings (descriptive; no route-level PASS/KILL)

- **Footprint + candidate carry it**: P0 r >= 0.85 (M1 >= 0.799). The prefix adds little; the validator is largely
  a footprint-and-candidate scorer.
- **Height profile carries it**: P0 r < 0.75 and P1 r >= 0.85. The prefix matters, and its overall height
  profile is enough.
- **Layout matters**: P1 r < 0.75. Something about the arrangement of the placed blocks that a height map does not
  hold is carrying signal.
- Anything else: mixed, reported as is.
- Seed noise is about 0.001, so a difference of 0.01 or more between arms is treated as real; one seed per arm.

## Limits recorded in advance

- B0's 0.665 already includes footprint extent (width, depth) and progress fraction, which the model does not get
  directly with no prefix. P0 may therefore sit below B0; the reference is still the same scale for all arms.
- The footprint CNN sees the full 64x64 footprint shape, which B0 summarises as two numbers, so P0 can exceed B0
  without any prefix.
- A height map still leaks some layout (it shows where the prefix is). It is a floor on what layout adds, not exact.
- One seed, coarse blocks, raw orientation. Real-vs-swap is a proxy; human agreement is unmeasured.
