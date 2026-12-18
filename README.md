# GenerativeTowns

**Generative Towns turns a map into a town.** Give it building footprints (drawn, or read from a map image) and heights, and
it produces a 3D massing for every building, ready to edit, detail and export. The research question is how best to
generate clean, solid, plausible building massing from a footprint, so the repository keeps every approach we tried side
by side, with the same data and the same scorers, instead of declaring one the winner.

The approaches (each is a folder under [`methods/`](methods/)):

| Approach | In one line |
|---|---|
| [`height_field`](methods/height_field/) | A small U-Net predicts a height per footprint cell, then a roof program. Fast; runs in the browser. |
| [`footprint_diffusion`](methods/footprint_diffusion/) | SDFusion diffusion conditioned on the footprint, and SDEdit. |
| [`dense_volume`](methods/dense_volume/) | 64^3 latent diffusion over a whole SDF volume, with learned refiners. |
| [`latent_set`](methods/latent_set/) | Diffusion over a set of latent tokens decoded by a frozen Dora-VAE. |
| [`detail_composition`](methods/detail_composition/) | A coarse monolith plus a library of real architectural elements. |
| [`voxel_placement`](methods/voxel_placement/) | Blocks placed one at a time, each checked by a learned validator. |
| [`sculptor`](methods/sculptor/) | Sculpt an SDF building in the browser; a generative snap adds architecture. |
| [`town_service`](methods/town_service/) | Footprint image to a whole town, with export. |

![Voxel placement: a building a third, two thirds and fully placed block by block, and the same rules without the validator](site/img/fig_voxel.png)

*Voxel placement: a learned validator picks each block ([video](https://danvisai.github.io/SDFusion/#voxel)). Right: the same rules without it.*

- [Project page](https://danvisai.github.io/SDFusion/): videos, each approach explained, and a height-field demo that runs in the browser.
- [Paper](docs/research/paper/gentowns.pdf) (source in [`docs/research/paper/`](docs/research/paper/)): the approaches side by side. It does not name a winner.
- [Full demo on Hugging Face](https://huggingface.co/spaces/danvisimhadri/GenerativeTowns) (private Space; town map, arm comparison, SDF Sculptor, voxel placement).
- Built on [SDFusion](https://github.com/yccyenchicheng/SDFusion); its original README is [README_UPSTREAM.md](README_UPSTREAM.md).

## Setup

You need Linux, Python 3.9, git, and a CUDA GPU for anything beyond the height-field arm (an A100 80 GB was used; nothing needs more than 25 GB).

```bash
git clone https://github.com/danvisai/SDFusion.git && cd SDFusion

# 1. Environment (exact versions that produced the results; Python 3.9 only, newer Pythons cannot install these pins)
python3.9 -m venv sdfusion
./sdfusion/bin/pip install -U pip "setuptools<81" wheel
./sdfusion/bin/pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 numpy==2.0.2 --extra-index-url https://download.pytorch.org/whl/cu126
#    torch goes first because pytorch3d and clip are built from source against it (needs nvcc, CUDA 12.6 toolkit;
#    set TORCH_CUDA_ARCH_LIST to your GPU, e.g. 8.0 for an A100). Then everything else:
./sdfusion/bin/pip install --no-build-isolation -r requirements-frozen.txt --extra-index-url https://download.pytorch.org/whl/cu126
#    each method also lists just what it needs: methods/<name>/requirements.txt

# 2. Weights: log in once, then fetch what a method needs (the weights repository is private)
./sdfusion/bin/pip install huggingface_hub && ./sdfusion/bin/hf auth login
./sdfusion/bin/python methods/fetch_weights.py --list          # what each method needs, with sizes
./sdfusion/bin/python methods/fetch_weights.py height_field    # or --all

# 3. Third-party code and codec (latent_set, town_service): see REPRODUCING.md section 3
#    external/Dora and external/dora_vae_1_1.ckpt

# 4. Data: only needed to train or evaluate. See data/README.md
```

Then run something:

```bash
./methods/run                                              # list the methods
./methods/run sculptor -m uvicorn inference_service:app --port 8099    # SDF Sculptor, open /sculpt.html
./methods/run town_service -m uvicorn town_generate_service:app --port 8767    # town editor, open /
./methods/run height_field --test                          # a method's tests
```

Training and data notes: [`data/README.md`](data/README.md) (the one common data file every method reads) and each method's
`README.md`. [REPRODUCING.md](REPRODUCING.md) has the long version, including rebuilding the corpus.

## Where things are

| Path | What |
|---|---|
| [`methods/`](methods/) | One folder per method: code, tests, README, `requirements.txt`, `weights.txt`, `DEPENDS`. `common/` is shared code, `evaluation/` the neutral scorers. |
| [`docs/`](docs/README.md) | All documentation; [docs/README.md](docs/README.md) is the directory of it. |
| [`site/`](site/) | The project page (GitHub Pages): videos, figures, paper PDF, browser demo. |
| [`hf/`](hf/) | Builds and publishes the Hugging Face Space and the data export. |
| [`data/`](data/README.md), `weights/`, `outputs/` | Large files, not in git (see Setup). |
| `execution/artifacts/` | Numerical evidence (JSON) that the paper and docs cite. |
| `external/` | Third-party code: Dora, CLIP, Hunyuan3D-2 and others. |

Hugging Face: the public model [`danvisimhadri/SDFUSION`](https://huggingface.co/danvisimhadri/SDFUSION) holds the older
checkpoints and the demo-serving bundle; the private repositories hold the weights
(`danvisimhadri/sdfusion-massing-weights`) and the corpus (`danvisimhadri/sdfusion-massing-data`, `real_massing_v1/`,
the paper's 35,776 buildings).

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
| `tickets.md` | Historical material, not the current queue |

## Verification

Every method has its tests; the folder boundaries are checked too:

```bash
./methods/run height_field --test      # or any other method
python methods/check_boundaries.py     # fail if a folder imports one it does not declare
```

`methods/sculptor/test_branches.py` and `test_sculpt_flows.py` need the sculpt service running on port 8099
(`./methods/sculptor/run_sculpt.sh 8099`). `methods/height_field/test_demo_e2e.py` clicks through the project page in
Chromium and Firefox and needs `playwright`. The town test without `--geometry-only` loads real A2/Dora models.
Passing tests do not prove trained-model quality, visual acceptance or live GPU serving.

## Documentation and work tracking

Use [PROJECT_STATE.md](docs/PROJECT_STATE.md) → [INTEGRATION_STATE.md](docs/INTEGRATION_STATE.md)
→ the relevant dated result and GitHub issue. [AGENTS.md](AGENTS.md) links tracker conventions.
A closed research ticket may record a negative finding; an implemented backend may still lack
a serving caller. Check each claim at that level.
