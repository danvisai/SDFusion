# M7: detail composed from real architectural elements (thesis claim C2)

**Claim.** Detail is ill-posed to *generate* at the data scale we can reach, so compose it from
understood real elements (retrieval plus deterministic placement), which beats monolithic detail
generation at equal data. Learned models make decisions; procedure and retrieval do realization.

## Approach
Detect parts of a building, retrieve matching real elements from a library, place and fit them
procedurally (facade recohere, ornaments, weathering, relief displacement, coherent add-and-bake).

## Data inputs
`data/element_library_v1` (677 MB), `data/detail_pairs_v1`, `data/ornaments_v1`, BuildingNet.

## Algorithm
`scene/{composer_detail,element_lib,sdf_detail,sdf_weather,sdf_recipes}.py`,
`scripts/foundations/{build_element_library,make_detail_pairs,train_part_set_refiner,train_layout_planner,
decide_c2_kill_gate}.py`, `scripts/server/{element_fit,facade_recohere,layout_detail,ornaments,paint_relief}.py`,
`scripts/appearance/{relief_displace,texture_bake}.py`.

## Outputs and results
Facade, ornament, balcony and dome sheets (see `a0/README_A0.md` for figure provenance); the kill
gate for C2 (`decide_c2_kill_gate.py`).

## What went right
Retrieval-and-place gives sharp, coherent detail that no generator matched. The failed detailizers
(REPA, adaLN, L1-GAN, Layer-A) are the evidence that detail *generation* is the wrong tool.

## What did not
The comparative C2 proof (#11) is **closed stale**. The thesis and ADRs 0001 to 0004 remain recorded
hypotheses, not a completed comparative proof. This method is inactive and is *not* a claim of the poster.

## Code and evidence
`docs/adr/`, `.scratch/transform-composition-proof/`, `docs/wayfinding/clean-structural-generation/`.
Branch: `cleanup/finalize-transform-composition-2026-07-10`.

## Verify
`./methods/run detail_composition --test`. Some server tests need a live service and weights and report NO-TESTS under unittest.
