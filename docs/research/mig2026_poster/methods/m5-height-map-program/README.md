# M5: height-map generator and typed carving program (the poster's headline)

**Claim.** A building is a short, typed, editable program over a height field. A small network
predicts that height field from footprint and height alone, and deterministic rules compile the
program into a watertight solid. This is the first generator on the project's record that actually
carves instead of returning its own input.

## Approach
Measurement first (#10): on all 714 held-out buildings the blockout has `missing` = 0, 100% of the
carve volume lies above the top ground-truth voxel of its column, and through-voids number 0. So the
corpus is exactly `{(z,y,x): y0 <= y <= top(z,x)}`, a **64x64 height map**. The 3D vecset diffusion
(m4) had been solving a 2.5-D image problem in a representation that destroyed its structure.
Moving the output space to the height map breaks the near-identity failure.

Two separately measured halves:
- **Recovery** (compiler-style, not learned): fit a `Layer`/`Ramp`/`CutRoof` program to a real
  building by constrained beam search. Its score bounds what the vocabulary can express.
- **Generation** (learned): predict the height field (and optionally a program) from footprint and
  height. Its score is what a user receives.

## Data inputs
Footprint mask, `height_m`, region id from `real.h5`; 26,064 train rows; scored on the pinned 714
(411 carve-needing). Optional: BuildingWorld wireframes for Ramp candidates (m8).

## Algorithm
1. **Label**: per-column carve depth `d = extent - top`, classified over 64 levels (cross-entropy,
   not MSE: MSE returns a mean roof nobody built).
2. **Net**: small footprint-conditioned CNN, ~16 min on one A100 for 40 epochs
   (`scripts/foundations/train_height_map_generator.py`, `--objective ce`).
3. **Decode**: median decode. Depth is clamped to `[1, extent]`, so the arm is purely subtractive and
   `extra` can never be worse than doing nothing.
4. **Optional fuse**: `--fit_decode` runs the prediction back through the program fitter, trading a
   little surplus for 5.5x less degeneration.
5. **Realize**: `scene/sdf_edit.py` compiles operations to an SDF; operations keep stable IDs and are
   individually editable (bidirectional Layer/Ramp edits, #140).
6. **Fit**: `scripts/foundations/recover_massing_programs.py` (beam search, K = 4 or 16).

## Outputs and results (n = 411)
| arm | missing | extra | degen. | 3D IoU |
|---|---|---|---|---|
| height map CE + median (generation) | 0.0385 | **0.0603** | **0.0268** | **0.8948** |
| + fused through the fitter | n/a | 0.0807 | **0.0049** | n/a |
| program recovery K=4 | 0.0000 | 0.0177 | 0.0000 | 0.9826 |
| program recovery K=16 | 0.0000 | 0.0019 | 0.0000 | 0.9981 |

Beats the footprint envelope on 100% of decided rows and is footprint-exact by construction.
On the 303 already-flat buildings every height-field arm returns the extrusion exactly.

## What went right
- Carves the right amount: a 74% surplus reduction versus the blockout (0.2308 to 0.0603), while the
  shipped 49M latent model was worse than its own input (0.2357).
- Editability costs little accuracy: a 4-operation program reaches 3D IoU 0.9826.
- Human accepted the blockout appearance on 2026-08-28.

## What did not (carry these into the paper's limits)
- It carves the right amount in the wrong form: a rounded mound where the real roof is planes
  meeting at a ridge. Coherent pitched form is not established.
- The live service returns meshes and discards the program, so editability holds for *recovered*
  programs, not *generated* ones. `fit_decode` is measured in evaluation only, not wired in.
- Edit locality (#179): validity preserved but locality **fails** (31.7% operation-level and 41.9%
  occupancy-level pass; 461 pairs, 40 buildings). #180: 330/330 valid condition checks, placeholder
  massing only.
- The assignment/type 2x2 (#138, #139, #140): no cell passes `PROGRAM_BAR`. #134's direct
  few-vertex fitter was tested and killed.
- Through-void operations (courtyard, notch, passage) are untestable at LoD2/64^3 (zero voids).

## Code and evidence
`scripts/foundations/{train_height_map_generator,recover_massing_programs,eval_massing_arms,five_arm_scorecard,carving_trace,guided_edit_completion_proxy,block_coordination_real_footprints}.py`,
`scene/{sdf_edit,sdf_primitives}.py`, `weights/massing-heightmap/heightmap_ce.pt`.
Records: `docs/wayfinding/solid-first-subtractive-modeling/` (#10, #126, #127, #129 to #140, #153, #179 to #181).
Open: #181 five-arm scorecard (H1a), #2 integration, #154 void annotations.

## Verify
`bash verify.sh` (unit/contract tests) and the end-to-end reproduction in `../VERIFICATION.md`.
