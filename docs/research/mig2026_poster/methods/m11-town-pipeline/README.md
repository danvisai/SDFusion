# M11: OSM tile to town (service, editor and appearance)

**Question.** Does the pipeline run end to end: an OpenStreetMap tile becomes a town of editable,
textured buildings with no manual modelling?

## Approach
Extract footprints from OSM, generate massing per footprint with a selectable arm (A2 from m4, the
height-map generator from m5, or retrieval from m6), compile solids, add deterministic site context,
render, optionally texture.

## Data inputs
OSM tile (`methods/town_service/extract_osm.py`), footprint polygons and heights, generator weights
(`weights/massing-*`), Showcase assets (`methods/common/web/vendor/`).

## Algorithm
`methods/town_service/town_generate_service.py` (FastAPI, separate from the older recipe/sculpt service),
`footprint_extract_service.py`, `town_export.py`, `scene/{run_demo,sdf_recipes,gsplat_*}.py`,
`scripts/appearance/{texture_bake,relief_displace,gbuffer_neural_render}.py`. Start it with
`methods/town_service/run_web_demo.sh 8099` (original demo) or the uvicorn command in `README.md`.

## Outputs and results
An OSM tile becomes **62 generated buildings** (poster Fig. 3), compiled solids in a deterministic
site context, and OBJ/GLB export. `test_town_generate.py --geometry-only` checks geometry without models.

## What went right
The end-to-end path works and serves the arms of m4/m5/m6 interchangeably.

## What did not
The live service returns meshes and **discards the program**, so generated buildings are not yet
editable as programs. Map #97 tickets #102, #104, #105, #135 and the town-experience map #106
(#107 to #112) remain open. Hidden controls of the older service must not be described as features.

## Code and evidence
`docs/wayfinding/{footprint-town-demo,bitmagic-inspired-town-experience,clean-supervisor-demo}/`,
`docs/research/bitmagic-world-builder-adoption.md`, `outputs/pipeline_demos_side_by_side.mp4`.

## Verify
`./methods/run town_service --test`, plus `methods/town_service/test_town_generate.py --geometry-only` (run in
the last verification). Without `--geometry-only` it loads real A2/Dora models.
