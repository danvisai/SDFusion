# M3: dense-grid solid massing and surface refinement (map #24, #34, #52, #58)

**Question.** Can the SDFusion latent diffusion produce *solid, footprint-matching massing*, and can
its rough surface be made crisp?

## Approach
Retrain the Stage-3a latent diffusion on real LoD2 buildings only, from scratch, conditioned on a
footprint volume plus a region channel. Then try to refine the surface (SDF refiners, a latent
corrector, x0-sharp fine-tuning).

## Data inputs
`real.h5` (34,346 train rows), region ids, footprint volumes. 60 held-out LoD2 buildings for the gate.

## Algorithm
`launchers/train_stage3a*.sh` trains the diffusion (120,000 iterations, bs 16, lr 1e-4,
p_uncond 0.1, `--use_region 1`, era/floors dropped). `methods/common/baseline_gate_eval.py`
scores the #27 acceptance gate (collapse, fragmentation, footprint IoU, human montage sign-off).
Refinement: `scripts/foundations/{train_refiner,train_latent_corrector,train_coherent_refiner}.py`,
`methods/sculptor/refine.py`.

## Outputs and results
Gate **PASSED** (2026-07-20): footprint-IoU median 0.43 to **0.89**, p10 0.28 to **0.80**, collapse
0%, human visual sign-off "solid footprint-matching blocks". Shipped as the dense-grid generator.

## What went right
"Breaking apart" was a BuildingNet thin-shell artifact. Retraining on 35k solid LoD2 footprint-paired
buildings fixed it, and the gate shows massing solidity is reachable.

## What did not
- Surface roughness hits a hard **~0.0047 ceiling** (GT floor 0.0041): every SDF-space and latent
  corrector converged to it (#34 refiners, #52, #58, #59 latent corrector NEGATIVE).
- The shipped 49M model is *worse than its own input* on `extra` (0.2357 vs 0.2308): it learned
  near-identity. That is the failure m5 was built to break.
- Dense-grid and latent-set routes (m4) converge to the same accuracy despite a 19x parameter gap.

## Code and evidence
`docs/wayfinding/{solid-massing-generation,massing-surface-fidelity,diffusion-latent-accuracy,crisp-massing-model}/`,
`methods/common/models/stage3a_model.py`, `methods/common/baseline_gate_eval.py`, `execution/artifacts/baseline_gate_eval_lod2-final.json`.

## Verify
`./methods/run dense_volume --test`
