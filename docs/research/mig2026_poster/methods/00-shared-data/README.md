# Shared data

One copy of the data serves every method. Nothing is duplicated into method folders. Paths are
relative to the repo root; the large files are untracked (gitignored) and live on `/scratch`.

## The corpus every massing method is scored on

| Item | Path | What it is |
|---|---|---|
| Real corpus | `data/real_massing_v1/real.h5` | 35,776 real LoD2 buildings in one schema: 64^3 signed-distance volume, footprint mask, `height_m`, `source_id`. Sources: 3D BAG Netherlands 11,776; NRW Germany 12,000; PLATEAU Japan 12,000 |
| Identity and ledger | `data/real_massing_v1/corpus_identity.h5`, `corpus_ledger.h5` | Pins which rows are which, so the held-out set cannot drift |
| Surfaces | `data/real_massing_v1/surfaces_{bag3d,nrw,plateau}.h5` | Recovered surface meshes used by the surface-fidelity methods (m3, m4) |
| Pinned held-out set | `execution/artifacts/massing_arms_eval_ship714.json` | 714 buildings training never reads: **411 need carving**, 303 already flat |
| Stratified split | `docs/wayfinding/solid-first-subtractive-modeling/153-stratified-split.md` | train 26,064 / val 2,592 / test 7,120 |
| Retrieval bank | built on the fly from the 34,909 non-held-out rows | used by 1-NN retrieval and the mean-roof baseline (m6) |

## Method-specific inputs

| Method | Extra data |
|---|---|
| m1 | `data/ShapeNet`, `data/BuildingNet_dataset_v0_1` (pretraining and conditioning), `data/bag3d_v1` |
| m4 | cached latents under `data/real_massing_v1`, `weights/massing-vecset/*.pth` |
| m5 | `weights/massing-heightmap/heightmap_ce.pt` |
| m7 | `data/element_library_v1` (677 MB), `data/detail_pairs_v1`, `data/ornaments_v1` |
| m8 | `data/real_massing_v1/buildingworld_*`, `bw188/`, `data/buildingworld_mesh`, `data/buildingworld_wireframe`, `program_labels_buildingworld.h5` |
| m10 | `vp_data/` (a sibling directory of the repo, outside git) |
| m11 | OpenStreetMap tiles (fetched by `scene/extract_osm.py`) |

## Rules every method follows

1. The 714 held-out buildings are never trained on; the populations 411 and 303 are never pooled.
2. Numbers from different populations are labelled as history, not merged into one table.
3. Recovery (the fitter sees the target) and generation (it does not) are always reported apart.

## Provenance of the data on disk (read this before trusting a path)

`/scratch` purges files that sit unaccessed. Evidence of that in this checkout: 542 tracked files
(`legacy/archive_2026-07-10/**`, many `docs/wayfinding/**/*.png`, `docs/professor_report/**`) are
missing from the old working tree, and the conda env had lost files (pymeshlab, fastapi testclient,
cuDNN ops). The env was repaired in this session (see VERIFICATION.md). The deleted tracked files
are intact in git history on `main`; restore with `git checkout origin/main -- <path>`.
Back up `data/real_massing_v1/` and `weights/` off-scratch before the next purge.
