# M1: SDFusion conditioned on a footprint volume (Phase A)

**Question.** Does a diffusion model trained on real buildings help at all, and how should the
footprint be given to it?

## Approach
Start from SDFusion (latent diffusion over signed-distance fields with a VQ-VAE codec). Condition it
on the footprint as a **3D volume** rather than a 2D image. The model learns what buildings
generally look like (a learned prior, not a copy of one).

## Data inputs
Real LoD2 buildings as 64^3 SDFs; ShapeNet and BuildingNet for pretraining/transfer; 3D BAG tiles.
Shared corpus in `../00-shared-data`.

## Algorithm
1. VQ-VAE encodes SDF to latent (`methods/common/models/vqvae_model.py`, `methods/footprint_diffusion/launchers/train_vqvae_bnet_v2.sh`,
   `Saved_Checkpoint/vqvae_v2_20260523`).
2. Latent diffusion U-Net trained with the footprint volume as conditioning
   (`methods/footprint_diffusion/sdfusion_model_img2shape.py`, `methods/footprint_diffusion/launchers/train_sdfusion_img2shape_smoke.sh`,
   `train_stage3a*.sh`).
3. Sample, decode, mesh.

## Outputs and results
Mean Chamfer distance 0.3313 to **0.1068** (about 3x) when the footprint is a 3D volume rather than
a 2D image (Dec 2025 M.S. thesis, ch. 4 Table 4.1; quoted on the poster as history).

## What went right
The 3D conditioning is a real, large effect, and it is the foundation Phases B and C build on.

## What did not
Sampling from pure noise is degenerate at this data scale, which is why m2 starts from a blockout.
Training logs from this phase live under `Logs_GT/` and `legacy/` and are historical.

## Code and evidence
`models/{sdfusion_model,sdfusion_img2shape_model,vqvae_model,shape_codec}.py`, `launchers/`,
`REPRODUCING.md`, `README_UPSTREAM.md`. Poster NOTES.md "Where every number comes from".

## Verify
`./methods/run footprint_diffusion --test` runs the unit tests. Full retraining is a multi-day GPU job; see
`REPRODUCING.md`.
