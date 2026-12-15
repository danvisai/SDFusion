# GenerativeTowns

Generate building massing from footprint polygons and height, with an architectural editing and
detail-composition research stack built on [SDFusion](https://github.com/yccyenchicheng/SDFusion).
The intended building representation is a symbolic recipe; the newer town-generation service
currently returns meshes and has not yet connected generated programs to recipe editing.

**Start with [the reconciled project state](docs/PROJECT_STATE.md)** for what is implemented,
measured, served, and still open. [CONTEXT.md](CONTEXT.md) records the thesis and vocabulary;
[INTEGRATION_STATE.md](docs/INTEGRATION_STATE.md) maps the actual code boundaries.
Original upstream documentation is preserved in [README_UPSTREAM.md](README_UPSTREAM.md).

## Project page, paper and weights

![Voxel placement: a building a third, two thirds and fully placed block by block, and the same rules without the validator](site/img/fig_voxel.png)

*Voxel placement, one of the approaches: a learned validator picks each block ([video](https://danvisai.github.io/SDFusion/#voxel)).
Right: the same rules without it.*

- [Project page](https://danvisai.github.io/SDFusion/): videos, each approach explained, and a height-field demo that runs in the browser.
- [Paper draft](docs/research/paper/gentowns.pdf): the approaches side by side. It does not name a winner.
- [Project guide](docs/PROJECT_GUIDE.md): what each component does, how to run it and where its results are.

The full demo (town map, comparison, SDF Sculptor, voxel placement) is the private Hugging Face Space
[`danvisimhadri/GenerativeTowns`](https://huggingface.co/spaces/danvisimhadri/GenerativeTowns). The weights are in the
private model repository `danvisimhadri/sdfusion-massing-weights`, under the same paths as here, so with access:

```bash
hf download danvisimhadri/sdfusion-massing-weights --include 'weights/*' 'outputs/*' 'voxel-placement/*' --local-dir .
```

The older SDFusion checkpoints, including the dense-volume model, are in the public `danvisimhadri/SDFUSION`; the corpus
is in the private dataset `danvisimhadri/sdfusion-massing-data` (`real_massing_v1/` holds the paper's buildings).

## The three serving surfaces

| Surface | Entry point | Current behavior |
|---|---|---|
| Footprint-town editor | `town_generate_service:app`, port 8767 | Draw/import footprints, set height, stream per-building meshes; compare alternatives at `/arms`. Default generator is A2. |
| Image footprint extraction | `footprint_extract_service:app`, port 8766 | Classical image processing used by the town editor. Separate process, no generator. |
| Original recipe/sculpt demo | `inference_service:app`, port 8099 | Recipe generation, SDEdit, detail, appearance and export APIs; `/sculpt.html` opens the sculptor. The index page's single-building, selected-building and export panels are hidden by the earlier demo-cull decision. |

The town editor uses the extraction and generation ports above (overridable with its `extract`
and `gen` query parameters). The original service can also serve `/town.html`, but that page
still calls the separate town/extraction services. The old index/sculpt local-storage bridge
does not establish an editable round trip for the new town generator.

## Run the footprint-town demo

Set up the environment and model/data prerequisites using [REPRODUCING.md](REPRODUCING.md),
noting its documented corpus-rebuild gap. In separate terminals:

```bash
./methods/run town_service -m uvicorn footprint_extract_service:app --host 0.0.0.0 --port 8766

./methods/run town_service -m uvicorn town_generate_service:app --host 0.0.0.0 --port 8767
```

Open `http://localhost:8767/`, or `http://localhost:8767/arms` for model/decode comparisons.
For remote use, forward both ports.

Startup currently loads Dora and `weights/massing-vecset/vecset_v4_surf.pth` unconditionally.
Height-map inference itself needs no codec, but **the service does not yet support a
height-map-only startup**. Optional height-map checkpoints resolve first from
`weights/massing-heightmap/`, then `outputs/height_map_generator/`; retrieval additionally
needs the height-field cache. `/health` reports available arms.

The seven supported arms are `envelope`, `heightmap_mode`, `heightmap_median`,
`heightmap_slope`, `heightmap_program`, `retrieval`, and `a2`.
Mode and median share one checkpoint and differ only in decoding.
The measured `fit_decode` fusion is **not a served arm**.
Height-map generation is deterministic at the scored setting; `roof_variation` is an
unvalidated demonstration control, not a measured diversity result.

## Run the original demo

Serving weights are documented under
[transfer/huggingface](transfer/huggingface/README.md); the original demo uses the
`demo-serving/` bundle, separate from the vecset checkpoints.

```bash
./methods/sculptor/run_web_demo.sh 8099
```

Open `http://localhost:8099/` or `http://localhost:8099/sculpt.html`.
The original recipe, planner/refiner/composer, and snap-prior weights differ from the newer
town generator's weights. Texture/render features load additional appearance models.
API availability is not a claim that every feature is currently visible or freshly validated.

## Layout: one folder per method

Each research method is a folder under `methods/` with its own code, `README.md`, `requirements.txt`, `weights.txt` and
a `DEPENDS` file naming the other folders it imports from. Shared code is in `methods/common/` and imports no method.
One launcher runs anything with exactly the right import path:

```bash
./methods/run                                   # list the methods
./methods/run height_field --test               # that method's tests
./methods/run sculptor -m uvicorn inference_service:app --port 8099
python methods/fetch_weights.py height_field    # its weights from Hugging Face
python methods/check_boundaries.py              # fail if a folder imports one it does not declare
```

| Folder | Method |
|---|---|
| `height_field/` | Footprint to height-field U-Net and roof programs |
| `footprint_diffusion/` | Footprint-conditioned SDFusion diffusion and SDEdit |
| `dense_volume/` | 64^3 latent diffusion (stage 3a) and learned refiners |
| `latent_set/` | Dora-VAE latent-set diffusion |
| `detail_composition/` | Coarse monolith plus a library of real elements |
| `voxel_placement/` | Block-by-block placement with a learned validator |
| `sculptor/` | SDF Sculptor service and its detail models |
| `town_service/` | Footprint image to a whole town |
| `voxel_editor/` | Whole-volume voxel editor prototype |
| `evaluation/` | The neutral scorers every method is compared with |
| `data_pipeline/` | Builds the corpus |
| `common/` | Shared models, datasets, SDF scene code, utilities, web pages |

All methods read one data file, `data/real_massing_v1/real.h5`; see `data/README.md`.

## Research and architecture

Learned models choose massing or architectural decisions; deterministic SDF/CSG and retrieval
realize them. The thesis separates massing transformation (C1) from detail composition (C2).

Current massing work uses a small footprint-conditioned height-map generator and a
`Layer`/`Ramp`/`CutRoof` program fitter. The latest committed work (2026-09-06) concerns
BuildingWorld ingestion policy, not a completed new training run. Roof form and generated-program
integration remain open. Historical vecset alignment/convergence investigations are complete;
C2's comparative evidence effort is inactive.

| Code | Responsibility |
|---|---|
| `methods/town_service/`, `methods/sculptor/` | The separate APIs, recipe/refinement and appearance adapters; the web pages are in `methods/common/web/` |
| `methods/common/scene/sdf_edit.py`, `methods/common/scene/sdf_primitives.py` | Editable operations, SDF realization and validity helpers |
| `methods/common/models/shape_codec.py`, `models/networks/vecset_*.py` | Codec adapters and A2 token-set projection |
| `methods/latent_set/train_vecset.py` | A2 training on cached real/blockout latents |
| `methods/height_field/train_height_map_generator.py` | Height-map/program models, training, decoding and experimental scorecards |
| `methods/height_field/recover_massing_programs.py` | Program fitting, replay and block coordination |
| `methods/evaluation/eval_massing_arms.py` | Shared massing measurements and pinned evaluation |
| `docs/wayfinding/`, `execution/artifacts/` | Dated decisions/results and numerical evidence |
| `legacy/`, dated handovers, `tickets.md` | Historical material, not the current queue |

## Verification

CPU/headless checks cover geometry, program replay, validity helpers and model contracts:

```bash
env -u LD_PRELOAD -u LD_LIBRARY_PATH ./sdfusion/bin/python -m unittest \
    scene.test_sdf_edit test_recover_massing_programs \
    test_train_height_map_generator
env -u LD_PRELOAD -u LD_LIBRARY_PATH ./sdfusion/bin/python \
    methods/town_service/test_town_generate.py --geometry-only
```

The older demo's `test_branches.py` and `test_sculpt_flows.py` require its live service and
weights. The town test without `--geometry-only` loads real A2/Dora models.
Passing headless tests does not prove trained-model quality, visual acceptance, or live GPU serving.

## Documentation and work tracking

Use [PROJECT_STATE.md](docs/PROJECT_STATE.md) → [INTEGRATION_STATE.md](docs/INTEGRATION_STATE.md)
→ the relevant dated result and GitHub issue. [AGENTS.md](AGENTS.md) links tracker conventions.
A closed research ticket may record a negative finding; an implemented backend may still lack
a serving caller. Check each claim at that level.
