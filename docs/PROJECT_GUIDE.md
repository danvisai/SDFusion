# Generative Towns: project guide

How to find your way around the repository, what each component does, and how they connect.

Other entry points: [PROJECT_STATE.md](PROJECT_STATE.md) (ticket status), [INTEGRATION_STATE.md](INTEGRATION_STATE.md)
(what is wired to what), [`CONTEXT.md`](../CONTEXT.md) (thesis and vocabulary), and the
[per-method write-ups](research/mig2026_poster/methods/README.md). The full paper draft is in
[research/paper/](research/paper/gentowns.tex) (`bash build.sh`; `analysis.py` recomputes its tables).
Status statements here were last checked in December 2026.

## 1. What the project is

Input: a building footprint (a 2D polygon in metres) and a height. Output: a 3D building. The goal is a building
that stays **editable**, as a short program of typed operations, instead of a frozen mesh. Applied to every
footprint in an OpenStreetMap tile, it makes a town.

The project has tried several generators. The one that works today predicts a **height field** (roof height above
each footprint cell). A separate fitting step turns a height field into an editable program. Keep those two steps
apart: the network does not emit operations directly.

```
real LoD2 buildings ──ingest──> real.h5 ──┬─> train height-map generator ─> heightmap_ce.pt
                                          ├─> encode to latents ──────────> vecset (A2) denoiser
                                          └─> 1-NN retrieval bank

footprint + height ─> generator ─> height field ─┬─> voxels ─> mesh            (served today)
                                                 └─> fitter ─> program ─> SDF  (evaluation only)

program ─> EditableBuilding ─> add / undo / delete / replace operations ─> mesh
```

## 2. Glossary

| Term | Meaning |
|---|---|
| Footprint | 64x64 binary mask of the building outline seen from above |
| Blockout, envelope, extrusion | The footprint extruded to full height. The trivial baseline and most models' input |
| SDF | 64^3 signed distance field, the common geometry format |
| Height field | 64x64 array of roof heights. Every building in the legacy corpus is one of these |
| Carve depth | `extent - top` per column; what the height-map network classifies |
| Program | Ordered `Layer`, `Ramp`, `CutRoof` operations over a height field |
| `missing` | Share of the real building that was cut away (lower is better) |
| `extra` | Surplus volume left uncarved (lower is better) |
| Degeneration, collapse | `missing >= 0.15`: the building was eaten, not carved |
| `vs_input` | Overlap with the input blockout; near 1.0 means the model did nothing |
| Recovery | Fitting a program to a real building. Sees the answer; bounds what the vocabulary can express |
| Generation | Predicting from footprint and height only |
| Pinned 714 | The fixed held-out set; 411 need carving, 303 are already flat |
| A2 | The latent-set (vecset) diffusion model |
| C1, C2 | Thesis claims: transform (don't generate from noise); compose detail (don't synthesize it) |

## 3. Repository map

| Path | Contents |
|---|---|
| `scene/` | Geometry core: SDF primitives, edit engine, recipes, detail, OSM parsing, Gaussian splats |
| `models/`, `models/networks/` | Model wrappers and network architectures |
| `datasets/` | PyTorch datasets |
| `scripts/foundations/` | Research pipeline: ingest, splits, training, evaluation, diagnostics |
| `scripts/server/` | The three web services and their pages |
| `scripts/eval/` | Proof experiments: FID, transform-vs-noise, sculpt sweep, two-alternative study |
| `scripts/appearance/` | Texture and neural appearance |
| `scripts/voxel_placement/` | Build-order validator, policies, reinforcement learning, viewers |
| `scripts/*.py` | Older one-off trainers, ingest, and Hunyuan/OSM pipelines |
| `utils/`, `options/`, `preprocess/`, `configs/` | Inherited SDFusion support code and configs |
| `execution/artifacts/` | Numerical evidence (JSON). Cite these, not memory |
| `docs/wayfinding/` | One dated record per question: what was asked, the bar, the result |
| `.scratch/` | Records of the C2 transform/composition proof |
| `launchers/` | Shell launchers for long training runs |
| `tools/blender_addon/` | Blender bridge (see its README) |
| `external/` | Third-party code (Dora, Hunyuan3D-2 and others); not all in git |
| `data/`, `weights/`, `outputs/` | Large files, mostly not in git |
| `legacy/` | History. Do not build on it |

## 4. Components

### 4.1 Data

**Ingest.** `scripts/ingest_3dbag.py` (Netherlands) and `scripts/foundations/ingest_citygml_lod2.py --source nrw|plateau`
(Germany, Japan) write `data/real_massing_v1/real.h5` with `sdf`, `footprint`, `height_m`, `source_id`, `bag_id`,
`source_key` and class/style fields. `ingest_surfaces.py` recovers the surface meshes that `real.h5` does not store.
Licences and required credits are in [DATA_SOURCES.md](DATA_SOURCES.md) and `data_sources.py`.

**Corpus.** 35,776 legacy rows (NL 11,776, DE 12,000, JP 12,000), of which 35,623 are usable for height-map training
(34,909 train, 714 held out). BuildingWorld rows bring the file to 1,562,554.

**The Japanese rows carry no roof geometry.** PLATEAU was ingested at block-model level (LoD1): all 231 held-out
Japanese buildings are flat, and so was every row in a 300-row sample. Roof results therefore rest on Dutch and German
buildings only. See `docs/research/voxelizing-generated-massing.md`.

**Splits and protection.** `stratified_split.py` (region and tile stratified, 26,064 / 2,592 / 7,120),
`buildingworld_stratified_split.py`, `corpus_ledger.py`, and `utils/frozen_corpus.py`, which guards the row
identities the pinned held-out set depends on. There are two different splits: the pinned 714 and the #153 split.
Say which one a number uses.

**BuildingWorld.** `ingest_buildingworld.py`, `ingest_surfaces_buildingworld.py`, `dedup_buildingworld_geometric.py`,
`assign_buildingworld_region_buckets.py`, `buildingworld_baseline.py`, `recover_program_labels_buildingworld.py`.
The data is ingested, but no retrain on it has passed its gates.

### 4.2 Editable geometry (`scene/`)

| Module | Role |
|---|---|
| `sdf_primitives.py` | Torch SDF primitives, boolean operations, transforms |
| `sdf_edit.py` | `EditableBuilding`: base envelope plus `EditOp`s with stable IDs; add, undo, delete, replay, per-footprint coordination, validity |
| `sdf_recipes.py`, `sdf_detail.py`, `sdf_weather.py` | Style recipes, detail primitives, weathering |
| `composer_detail.py`, `element_lib.py` | Detail composed from a library of real elements |
| `mesh_cleanup.py`, `surface_sampling.py` | Mesh clean-up; point sampling for the codec |
| `extract_osm.py`, `run_demo.py` | OSM vector parsing and an early end-to-end demo |
| `gsplat_*.py` | Gaussian-splat placement, composition and rendering |

### 4.3 Height-map generator and program fitter (the main line)

`scripts/foundations/train_height_map_generator.py` holds the models, training, decoding, every baseline and the
scorecard. Arms: `ce` (per-cell classification over 64 depths; `--median_decode` is the accepted reading), `mse`,
`quantile`, `planes`, `program` (predicts assignment, type and plane slots), and slope variants. `--fit_decode`
refits a prediction through the program fitter.

`scripts/foundations/recover_massing_programs.py` is the fitter. It is a greedy or beam search, not a learned model.
`Layer` flattens a region to a height, `Ramp` fits a tilted plane, `CutRoof` erodes from the footprint edge.

Supporting: `eval_massing_arms.py` (the shared harness), `carving_trace.py` (step-by-step images),
`guided_edit_completion_proxy.py` (edit validity and locality; locality failed),
`block_coordination_real_footprints.py`, `five_arm_scorecard.py` (not yet run on the new split),
`void_semantic_sample.py` and `human_eval_rubric.py` (human annotation).

### 4.4 Latent-set diffusion (A2)

`models/shape_codec.py` (codec contract; Dora-VAE and the dense VQ-VAE adapters) →
`precompute_vecset_latents.py` (surfaces to latent tokens) → `scripts/train_vecset.py` with
`models/networks/vecset_denoiser.py` → `vecset_projection.py` (partial noise on a blockout latent, then denoise).
`token_alignment.py` and `align_cache.py` fix token order between blockout and real pairs. The `probe_*` and
`diagnose_*` scripts are the investigations into why it degrades its input. Still the town service's default arm.

### 4.5 Dense-grid SDFusion models

`models/sdfusion_*`, `stage3a_model.py`, `monolith_diffusion.py`, `datasets/stage3a_dataset.py`,
`datasets/monolith_pair_dataset.py`. Inherited SDFusion latent diffusion and the conditional massing models from
phases A and B. `refine.py`, `train_refiner.py`, `train_latent_corrector.py` try to sharpen surfaces.

### 4.6 Recipe and detail models

A recipe head (`recipe_param_diffusion.py`, `diff_recipe.py`, served by `recipe_inference.py`) predicts style
recipe parameters. Detail uses `part_layout_planner.py`, `part_set_refiner.py`, `element_fit.py` (retrieve and fit),
`ornaments.py`, `facade_recohere.py`, `paint_relief.py` (sketch to relief).

### 4.7 Voxel placement (`scripts/voxel_placement/`)

A newer line that builds a building block by block. `build_dataset.py`, `train_validator.py`, `validator.py`
(judges whether a placement is plausible), `legal_mask.py`, `generate.py`, `policy.py`, `rl_policy.py`,
`tournament_rl.py`, `preference_model.py`, `human_audit.py`, plus `arena_live.py`, `arena.html` and `rl.html` to
watch runs. The Space's `/voxel` page (`hf/space/voxel.py`)
runs validator search on a drawn footprint; its video and figure are on the project page. Records:
`docs/wayfinding/voxel-placement/`. The validator passed its pilot; rewards built on it can be
exploited.

### 4.8 SDF Sculptor (editing a solid)

`scripts/server/web/sculpt.html`, served by `inference_service.py`. Generate a base building (procedural recipe,
3D BAG retrieval, or recipe plus AI snap), add or subtract primitives with on-screen handles, then
**Make it architecture** (`/interpret_mass`, `layout_detail.interpret_mass`) turns the placed mass into a window,
door, dormer, tower, wing and so on, mostly by geometric rules with a learned planner override and BuildingNet
retrieval for some parts. Bake exports a `.glb`. It edits a volume plus a primitive list, not the typed height-field
program, and it does not use the height-map generator.

Run: `./sdfusion/bin/python -m uvicorn scripts.server.inference_service:app --port 8099`, open `/sculpt.html`.
Check: `scripts/server/test_sculpt_flows.py` (set `SCULPT_URL` for another port). On 2026-12-14 it passed 18 of 19: detail
re-cohere (`/recohere_details`) fails because `outputs/part_set_refiner/refiner.pth` is gone, and it cannot be
retrained until the BuildingNet grids and `part_instances.npz` are restored.
Video: `site/media/demo_town_arms_sculptor.mp4` (town editor, generator comparison, sculptor).

### 4.9 Appearance

`scripts/appearance/texture_bake.py` (textured asset for Unreal), `gbuffer_neural_render.py`,
`relief_displace.py`, `scripts/server/neural_appearance.py`, `town_export.py` (glTF export).

## 5. The three services

| Service | Port | Does | Main routes |
|---|---|---|---|
| `town_generate_service.py` | 8767 | Town editor and arm comparison | `/generate_building`, `/generate_town`, `/compare_arms`, `/arms`, `/health` |
| `footprint_extract_service.py` | 8766 | Footprints from an image | `/extract_footprints` |
| `inference_service.py` | 8000 or 8099 | Older recipe and sculpt demo | `/params_to_mesh`, `/refine_with_edit`, `/snap_sdf`, `/interpret_mass`, `/bake_texture`, `/export_town` |

Town service arms: `envelope`, `heightmap_mode`, `heightmap_median`, `heightmap_slope`, `heightmap_program`,
`retrieval`, `a2` (default). It returns meshes only. No program or operation IDs reach the client, so the older edit
engine cannot edit what the town editor generates. Closing that gap is the main integration task.

## 6. Running things

All commands run from the repository root. Two Python environments exist (`sdfusion/`, the one used and tested
here, and `venv/`). Unset `LD_PRELOAD` and `LD_LIBRARY_PATH` as shown.

```bash
P="env -u LD_PRELOAD -u LD_LIBRARY_PATH ./sdfusion/bin/python"

# All method tests (slow: well over 20 minutes), or one method
bash docs/research/mig2026_poster/methods/run_all.sh
bash docs/research/mig2026_poster/methods/m5-height-map-program/verify.sh

# Score the shipped generator and baselines on the pinned 714 (a few minutes on an A100)
$P scripts/foundations/train_height_map_generator.py \
  --ckpt heightmap_ce=weights/massing-heightmap/heightmap_ce.pt --median_decode --montage 0 --out result.json
#   add --fit_decode for the fitted-program arm

# Retrain it (about 16 minutes on an A100)
$P scripts/foundations/train_height_map_generator.py --objective ce --tag heightmap_ce --epochs 40 --montage 0

# Program recovery (CPU). Without --allowance 0 the fitter stops once extra <= 0.02
$P scripts/foundations/recover_massing_programs.py --max_ops 4 --beam 12 --branch 10 --montage 0
#   careful: this writes execution/artifacts/program_recovery_714.json, which is tracked. Pass --out to avoid that.

# Town editor: startup loads the Dora codec and can take more than 5 minutes from a cold disk
$P -m uvicorn scripts.server.town_generate_service:app --port 8767     # then http://localhost:8767/

# Older demo (loads the whole legacy engine, about 8 minutes)
./scripts/server/run_web_demo.sh 8099

# Build the poster
cd docs/research/mig2026_poster && module load texlive/20220321 && bash build.sh
```

Model weights: `weights/massing-heightmap/` and `weights/massing-vecset/`. The older demo's weights are described in
`transfer/huggingface/README.md`.

## 7. Finding things by task

| I want to | Start at |
|---|---|
| Understand a result | `docs/wayfinding/<topic>/<ticket>-*.md`, then its `execution/artifacts/` JSON |
| Change the metrics | `eval_massing_arms.py` |
| Add a generator arm | `train_height_map_generator.py`, then `ARM_ORDER` in `town_generate_service.py` |
| Add an edit operation | `scene/sdf_edit.py`, then the fitter's vocabulary |
| Add a data source | a new ingester, `data_sources.py`, `DATA_SOURCES.md` |
| See the UI | `scripts/server/web/` (`town.html`, `arms.html`, `sculpt.html`, `index.html`) |
| Know what is still open | GitHub Issues and `PROJECT_STATE.md` |

Ticket numbers (`#127`) are GitHub issues in `danvisai/SDFusion`; docs and script docstrings cite them.

## 8. What each approach does and where it stands

No approach is best at everything, and they were not all measured the same way, so this is not a ranking.

| Approach | What it gives you | Evidence so far | Limits |
|---|---|---|---|
| Extrusion, mean roof, 1-NN retrieval | Bounds and baselines | Scored on 411 held-out buildings | Retrieval destroys 16% of them |
| Height-map generator | Carved massing from footprint, height, region | 411 buildings, two decodes | Rounded ridges; small margin on Dutch buildings |
| Program fitter and edit engine | Typed operations: add, undo, delete | Recovery on 411 buildings | Edit locality failed its proxy; town service returns no program |
| Footprint-conditioned SDFusion and SDEdit | Volume generation, re-noise editing | Phase A Chamfer (thesis), 27-building test | High noise melts sharp forms |
| Detail composition | Parts retrieved from real elements | 277-building comparison | Test failed and is confounded |
| Dense-grid and latent-set (A2) diffusion | Full volumes, not limited to height fields | 411 and 714 buildings | Near-copy or damage of the input |
| Whole-volume voxel editor | Overhangs and voids (planned) | Design and prototype only | No result |
| SDF Sculptor | Direct add, carve, re-interpret on a solid | Flow tests, video | Demonstration, not a user study |
| Voxel placement | Block-by-block building | Validator pilot, one rater | Reward is exploitable |
| BuildingWorld fold-in | More data | Ingested | No retrain has passed its gates |

## Publishing the project page

`site/` is the public page and the in-browser demo, deployed by `.github/workflows/pages.yml` from `main`
(enable once under Settings, Pages, Source: GitHub Actions). `scripts/site/export_demo_model.py` re-exports the
model; `test_demo_parity.py` checks the browser code against the server; `test_demo_e2e.py` clicks through the pages.

## Hugging Face

| repository | holds |
|---|---|
| Space `danvisimhadri/GenerativeTowns` (private) | The demo on ZeroGPU: code, paper and videos, no weights |
| Model `danvisimhadri/sdfusion-massing-weights` (private) | Current weights under their repository paths; the list the demo loads is `WEIGHTS` in `hf/space/app.py` |
| Model `danvisimhadri/SDFUSION` (public) | The older SDFusion checkpoints, the dense-volume model, the demo-serving stack |
| Dataset `danvisimhadri/sdfusion-massing-data` (private) | The corpus. `real_massing_v1/` is an older 36,818-row snapshot; `real_massing_v1_paper/` has the meshes and identity of the paper's 35,776 rows |

The Space's sources are in `hf/space/`: `app.py` is a `gradio.Server` app over `town_generate_service`,
`inference_service` and `footprint_extract_service`; `web/space.js` sends the pages' GPU requests through Gradio's
client. `hf/build_space.sh <dir>` assembles it and `bash hf/push_space.sh` publishes it. It downloads its weights at
start-up with the `HF_TOKEN` secret (read access). To change a model, upload it to the weights repository under the same
path and restart the Space; `height_fields.npz` is uploaded compressed. To try the Space locally, build it into a
directory and run `python app.py` there with `hf/space/requirements.txt` and `gradio==6.33.0` (Python 3.12), logged in
with `hf auth login`. `hf/export_corpus.py` writes the paper's full corpus (32 GB) as a standalone directory.

## 9. Traps

- **Scratch purge.** `/scratch` appears to delete files not accessed for a while. In December 2026 it had damaged the
  conda env, removed tracked files from the working tree and lost some git objects. Keep weights and data backed up.
- **Missing trained files.** `outputs/part_set_refiner/coherent_refiner.pth`,
  `outputs/fit_recipes_buildingnet/best_params.npz` and `outputs/detail_generator/detail_gen.pth` are gone; the tests
  needing them cannot run.
- `*.png` is git-ignored; figures worth keeping must be force-added.
- Tests passing does not show model quality or that a service starts.
- All seven town-service arms returned a mesh when checked on 2026-12-14.
- Numbers from different populations (n = 16, 27, 277, 411, 714) are not comparable.
