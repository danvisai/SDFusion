# M2: SDEdit transform (thesis claim C1, Phase B)

**Claim.** Never sample a building from noise. Project a rough input onto the manifold of real
buildings. The *same* operator does generation (from a footprint blockout) and editing (from a user
sculpt), so editability is core, not a wrapper.

## Approach
Add partial noise to a crude blockout, then let the trained prior (m1) denoise it toward a
realistic building. This is the 3D analogue of SDEdit (Meng et al. 2022).

## Data inputs
Blockouts built from real footprints (`real.h5`), the m1 diffusion checkpoint, held-out buildings.

## Algorithm
Noise strength `s` selects how far the input moves: low `s` keeps the blockout, high `s` regenerates.
`methods/sculptor/sculpt_strength_sweep.py` sweeps `s`; `methods/common/transform_vs_noise.py` compares
transform against generating from noise; `methods/sculptor/refine.py` serves it;
`methods/sculptor/two_afc_study.py` runs the human two-alternative study.

## Outputs and results
- Median footprint IoU roughly doubled, **0.30 to 0.61**.
- **Not evidence for this method:** 0.472 vs 0.390 at n = 277 is footprint IoU for the C2 decomposition-vs-monolith
  kill gate (`.scratch/transform-composition-proof/issues/13-decide-c2-kill-gate.md`). That gate FAILED, and
  ticket 09 found 224 of those 277 ids had been trained on by Stage3a. The poster quoted it here until 2026-12-14.
- It recovers **massing**, not detail: the residual-correction net aligns footprint to ~0.999 IoU
  while detailed-shape IoU stays ~0.2.

## What went right
One operator serves generation and editing; massing improves a lot over noise.

## What did not
- No usable strength band after token-order repair (#87 to #95): the aligned retrain made collapse
  worse (46.36% vs the encoded control's 8.96%). Do not restart those runs.
- The latent-space corrector (#59) is NEGATIVE: it hits the same ~0.0047 roughness ceiling as
  SDF-space correction.
- The comparative proof of C1/C2 (#11) is closed stale; the thesis stays a recorded hypothesis.

## Code and evidence
`scripts/eval/{transform_vs_noise,sculpt_strength_sweep,two_afc_study,analyze_two_afc}.py`,
`scripts/server/{refine,test_sdedit_refine,test_endpoint_sdedit}.py`, `methods/footprint_diffusion/sdedit_bag3d_test.py`,
`docs/adr/0003-two-claim-thesis.md`, `.scratch/transform-composition-proof/` (tickets 09, 12),
`docs/wayfinding/{latent-token-order,diffusion-latent-accuracy}/`.

## Verify
`./methods/run footprint_diffusion --test`
