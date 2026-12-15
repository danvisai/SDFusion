# M9: whole-volume voxel transform (map #113)

**Question.** Instead of a typed program (m5), can a voxel-space corrector edit the *whole volume*,
including overhangs and voids the height-field cannot express, under an explicit validity contract?

## Approach
A competing empirical route beside m5, **not a replacement**. The A2 source (m4) proposes a volume; a
corrector pass makes it valid and closer to the real manifold. Any change to the recipe contract needs
this map's explicit gate.

## Data inputs
A2 latents and caches (#119), BuildingWorld void/passage verification (#119), supervision cohorts (#115),
absolute-occupancy plumbing (#125).

## Algorithm
Hard validity contract (#117), preregistered success and kill gates (#118, settled 2026-09-18 with the
ticket owner), absolute-occupancy plumbing (#125), region-free A2 retrain (#188, see m8). The editor
prototype is `methods/voxel_editor/prototype_voxel_editor.py`.

## Outputs and results
Planning and prototype only. #114 to #116 settled; #117 and #118 settled; #119 void-passage
verification done; #120 to #124 and spec #125 open. No whole-volume result exists yet.
The #188 retrain, its only run, is GUARD BROKEN (see m8).

## What went right
Gates are fixed before any experiment, so a result cannot be argued into a pass afterwards.

## What did not
No empirical claim yet. Do not cite any m9 number as a result.

## Code and evidence
`docs/wayfinding/whole-volume-voxel-transform/`, `docs/research/{voxelizing-generated-massing,
voxel-diffusion-fill-mechanisms,voxel-editor-feasibility-prototype}`. Remote-only branches:
`research/whole-volume-voxel-state`, `research/whole-volume-voxel-reversibility`,
`research/authentic-a2-voxel-supervision`, `fm/sdfusion-validity-contract-117`.

## Verify
`./methods/run voxel_editor --test`
