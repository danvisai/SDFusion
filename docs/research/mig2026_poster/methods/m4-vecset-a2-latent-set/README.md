# M4: latent-set (vecset) diffusion, "A2" (maps #61, #69, #87, #92)

**Question.** If dense-grid surfaces plateau (m3), does a query-based latent-set representation
(3DShape2VecSet, with a Dora/TripoSG-style codec) give crisp massing that can also be edited?

## Approach
Encode each building to a set of latent tokens, train a token-set denoiser, and use it to project a
blockout toward the real manifold (the m2 operator, in a different representation).

## Data inputs
Cached real and blockout latents (34,909 train pairs), held-out n = 16 to 714, frozen codecs under
`weights/massing-vecset/*.pth`.

## Algorithm
`methods/latent_set/train_vecset.py` (49.4M params), `methods/common/models/shape_codec.py` and `models/networks/vecset_*.py`
(codec adapters), `methods/latent_set/token_alignment.py` (aligned-pair objective), `scripts/foundations/
{precompute_vecset_latents,vecset_cohort,run_aligned_retrain,eval_massing_arms}.py`.

## Outputs and results
- Crisp-ceiling probe (#63): **POSITIVE**, vecset decoder reaches the GT crispness floor, clearing the
  0.0047 dense-grid wall.
- A2 first run (#66): NEGATIVE. The projection degrades its own input (3D IoU 0.837 to 0.347 at the
  gentlest strength).
- Aligned-pair training: 0.611 vs the pre-registered 0.840, the **sixth negative**; "the point to stop".
- Frozen codec round-trip gate: **NEGATIVE**, codec is 2.4x rougher than ground truth.
- Band fix (#69): works on **29 of 48** buildings, but guts 19 to hollow shells (IoU 0.353).
- #92 aligned retrain, 4 arms to step 240,000: **NOT MET**, "and not met transiently". Collapse
  46.36% vs encoded control 8.96%.

## What went right
The codec ceiling is real and high, token-order corruption was found and fixed (#87 to #91), and
the evaluation harness (#69) became the shared measurement tool for m5.

## What did not
Every generator in this line converged to returning its input. The cause was the output space, not the
model (see m5). **Do not restart these runs from an old handover's "next" paragraph.**

## Code and evidence
`docs/wayfinding/{crisp-massing-vecset,vecset-convergence,latent-token-order}/`,
`weights/massing-vecset/`. The deployed A2 is still served by the town service (m11).

## Verify
`./methods/run latent_set --test`
