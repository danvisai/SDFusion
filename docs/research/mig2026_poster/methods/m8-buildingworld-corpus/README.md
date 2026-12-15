# M8: BuildingWorld corpus fold-in (map #156, #183, #188)

**Question.** Does adding BuildingWorld (about 1.5M buildings, 19 cities) to the 35,776-building
corpus improve the massing generator?

## Approach
Ingest, normalize, deduplicate and split the new buildings under pre-registered policies, then
retrain m5's generator and judge it against the frozen model and a noise band.

## Data inputs
`data/buildingworld_mesh`, `data/buildingworld_wireframe`, `data/real_massing_v1/buildingworld_*`,
program pseudo-labels `program_labels_buildingworld.h5`.

## Algorithm
Policies: CRS/units (#165), watertightness (#166), provenance (#167), sampling cap (#168),
geometric duplicate gate (#160), frozen identity (#162). Code in `scripts/foundations/
{ingest_buildingworld,ingest_surfaces_buildingworld,dedup_buildingworld_geometric,
buildingworld_stratified_split,a2_buildingworld_bar,score_buildingworld_checkpoint,
recover_program_labels_buildingworld}.py`. Retrain ladder (#183): arm 1 noise control, arm 2 corpus
plus style-bucket region, arm 3 drop-region control. Region-free A2 retrain (#188).

## Outputs and results
- Corpus ingested (1,562,401 rows in the cache; 18.5 min parallel build).
- #183 arm 2: **KILL** on the BuildingWorld gate (full retrain, ~5.9 h). Arm 3: **KILL**, closed by
  owner ruling, not counted as a failure.
- #188 region-free retrain: **GUARD BROKEN** (2026-09-22), with a pre-registered bar written
  before any training step.

## What went right
The pre-registration discipline: bars, noise bands and kill rules were fixed before looking, and a
no-op was verified to score GUARD BROKEN on G1 alone, so the bar cannot be passed by doing nothing.

## What did not
No retrain on the larger corpus has passed. The poster states this: "no result here uses it".

## Code and evidence
`docs/wayfinding/buildingworld-corpus/`, `docs/wayfinding/whole-volume-voxel-transform/188-a2-retrain.md`.

## Verify
`./methods/run data_pipeline --test` (tests that need `real.h5` or BuildingWorld archives skip if absent).
