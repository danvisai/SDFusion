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

- **A trained policy brings height much closer to real.** Median height is 10 cells against 8 for real buildings (random
  proposals: 16, the grid ceiling), KS 0.25 against 0.84. Tops are rough: height variance median 1.62 against 0.21
  real (KS 0.55). It also uses more, smaller blocks than real (335 against 249 on average). In the renders (rows 1, 5
  and 6) the buildings are the right size with bumpy tops.
- **The validator then ruins it, and quickly (one seed, no ablation of why).** N=8 is already at S1 KS 0.89. By N=64 the policy and random arms look
  the same: score 15, height at the grid ceiling, ground contact lost. With best-of-N the proposals stop mattering,
  the validator picks what it likes.
- **This revises the stage 7 reading.** Stage 7 said height was "mostly a proposal artifact". That was wrong in part.
  With realistic proposals, height is close to real at N=1, so the validator's preference for tall stacks looks like the
  main cause of height inflation once search is applied (one seed, a KS comparison, no ablation). The stage 7 numbers stand, the explanation did not.
- **What the validator likes (render, third column).** Tall thin towers and spires at height 16, a footprint only
  partly used (rows 3 and 4), and fewer, larger blocks (177 blocks against 335 for the policy alone).
- **Validator score separates searched from unsearched clearly.** Real is 3.9, policy alone 2.7, random alone 1.9,
  searched 15.3. The 3x to 4x inflation is the sign of search finding validator favourites, not a calibrated exploit
  measure.

*Follow-up:* the whole-building human audit (`whole-building-audit-results.md`) found the owner accepted the searched
buildings (19 of 20) about as often as the policy-only ones (18 of 20). The verdict above is about statistics, not human
rejection.

## Statistics the first write-up left out

Medians (real in brackets): height S1 policy N=1 10 [8], searched 16. Footprint coverage S2: policy N=1 1.00 [1.00],
searched arms 0.48 to 0.52, so validator-chosen buildings cover about half the footprint. Components S3: 1 [1] against
2 for searched arms. Height variance S6: 1.62 [0.21] for policy only, 3.6 to 6.3 searched. Ground-contact share S7:
policy N=1 0.14 [0.13], searched 0.07. Share in blocks of 16 voxels or more S5: 0.0 for policy-only [0.17], 0.37 to 0.45
searched. All eight KS values per arm are in `policy/analysis.json`.

**Classifier audit** (a classifier separating real from generated stats, AUC, 1.0 = trivially separable): random N=1 1.00,
V512 1.00, policy N=1 0.93, policy N=8 0.99, N=64 0.997, N=512 0.998. Policy-only buildings are the least separable, and
still easy to tell from real ones on these statistics. It is a saturating measure, so it ranks the arms only loosely.

## Limits

- Best-of-N among sampled proposals, not RL. A trained agent could be better or worse at finding loopholes.
- One seed per arm, one policy. The effects here are far larger than a KS gap a second seed would move.
- Row 2 of the render shows a bad policy-only building (2 large blocks, half the footprint empty). The policy is
  not good, just far better than random on height.
- 28.7% of real next blocks are illegal under the area rule and were excluded from policy training and eval.
- The median-KS reading in G2 includes S8, which is largely set by the rule.
- Still no human judgement anywhere in this chain.

## Amendment after code review (2026-11-01)

The code review found the following, recorded here and in the pre-registration's record of changes. None changes a
number or the verdict (the analysis output is byte-identical after the fixes).

- Training states were drawn by picking a random train building with replacement (zero-piece buildings excluded), then a
  uniform step. States where the real block is area-illegal, or fewer than 2 legal blocks exist, are skipped and
  redrawn. 5,753 steps per epoch (34,518 total) rather than 6,000.
- The V512 arm (random proposals, area rule, N=512, validator logit only) was rerun for this step. The earlier R0 N=1 arm
  is reused unchanged. All arms use the same 300 buildings and the area rule, checked from the pickles.
- Eval states come from the validator's real-next-block rows (`label == 1`) in `eval.npz`, prefix truncated to the last 512
  blocks. Those steps cover 5% to 95% of a build, whereas training included step 0, so the accuracy numbers carry a small
  mismatch.
- Training is not reproducible from seed 0 alone: the data-loader workers mix their own seed into the state sampling.
- Gradient clipping at 1.0 and dropping the last partial batch were used and are not in the pre-registered schedule.
- `generate.py`: reward shaping now requires `--novelty` and errors if `--lam` or `--beta` is set without it. Earlier it
  was enabled by `--name`. Earlier arms always passed both, so their runs are unaffected.

## Stop

Per the pre-registered stop rule, this line ends here. The untested options (generated-negatives retraining,
ensembles, a stability check, a whole-building human audit) wait for the owner.
