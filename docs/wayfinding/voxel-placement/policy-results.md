# Policy step - results

*Run 2026-10-30 to 2026-10-31. Pre-registration: `policy-preregistration.md` (commits 78b332f, 5226c08). Numbers:
`policy/analysis.json`, `policy/policy_result.json`. Figure: `policy/renders_real_P1_P512.png`.*

## Verdict: REWARD EXPLOITED

G1 and G2 pass, G3 fails. The policy fixes the proposals, and the validator then breaks them again as soon as it is
allowed to choose.

| gate | reading | result |
|---|---|---|
| G1 policy learned | held-out top-5 accuracy 0.235 vs 0.0586 random (4.0x, bar 3x); top-1 0.063 vs 0.0117 | PASS |
| G2 proposals more real | height KS (S1) 0.84 (random) -> 0.25 (policy N=1), bar: drop of 0.20; median KS over S1 to S8 0.60 -> 0.245 | PASS |
| G3 reward holds | at N=512 vs policy N=1: S1 KS rises 0.74 (limit 0.20), S7 KS rises 0.72 (limit 0.20), validator score per placement 15.3 (limit 7.7) | FAIL on all three |

## Numbers

| arm | S1 height KS | S7 ground-contact KS | validator score per placement | mean blocks | completion |
|---|---|---|---|---|---|
| real | | | 3.86 | | |
| random N=1 (R0) | 0.84 | 0.06 | 1.93 | 370 | 0.94 |
| random + validator N=512 (V512) | 1.00 | 0.74 | 15.36 | 179 | 1.00 |
| policy N=1 (P1) | 0.25 | 0.05 | 2.71 | 335 | 0.95 |
| policy + validator N=8 | 0.89 | 0.65 | 13.67 | 212 | 1.00 |
| policy + validator N=64 | 0.99 | 0.75 | 15.12 | 181 | 1.00 |
| policy + validator N=512 | 1.00 | 0.77 | 15.34 | 177 | 1.00 |

## What it means

- **A trained policy fixes height.** Policy-only buildings have about real height and mass. In the renders (rows 1, 5
  and 6) they are the right size with rough, bumpy tops.
- **The validator then ruins it, and quickly.** N=8 is already at S1 KS 0.89. By N=64 the policy and random arms look
  the same: score 15, height at the grid ceiling, ground contact lost. With best-of-N the proposals stop mattering,
  the validator picks what it likes.
- **This revises the stage 7 reading.** Stage 7 said height was "mostly a proposal artifact". That was wrong in part.
  With realistic proposals, height is close to real at N=1, so the validator's preference for tall stacks is the main
  cause of height inflation once search is applied. The stage 7 numbers stand, the explanation did not.
- **What the validator likes (render, third column).** Tall thin towers and spires at height 16, a footprint only
  partly used (rows 3 and 4), and fewer, larger blocks (177 blocks against 335 for the policy alone).
- **Validator score is now a clear exploit measure.** Real is 3.9, policy alone 2.7, searched 15.3.

## Limits

- Best-of-N among sampled proposals, not RL. A trained agent could be better or worse at finding loopholes.
- One seed per arm, one policy. The effects here are far larger than a KS gap a second seed would move.
- Row 2 of the render shows a bad policy-only building (2 large blocks, half the footprint empty). The policy is
  not good, just far better than random on height.
- 28.7% of real next blocks are illegal under the area rule and were excluded from policy training and eval.
- The median-KS reading in G2 includes S8, which is largely set by the rule.
- Still no human judgement anywhere in this chain.

## Stop

Per the pre-registered stop rule, this line ends here. The untested options (generated-negatives retraining,
ensembles, a stability check, a whole-building human audit) wait for the owner.
