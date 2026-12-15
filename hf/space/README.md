---
title: GenerativeTowns
emoji: 🏘️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
tags: [3d, building-generation, procedural-content-generation]
models:
  - danvisimhadri/sdfusion-massing-weights
  - danvisimhadri/SDFUSION
datasets:
  - danvisimhadri/sdfusion-massing-data
---

# Generative Towns

Building massing from a footprint: several approaches side by side. Code: https://github.com/danvisai/SDFusion.
None of the approaches meets all of faithful massing, clean roofs and stable editing; these are research weights.

## The demo

| page | what you can do | runs on |
|---|---|---|
| Town map (`/town`) | Draw footprints or import a map image, then generate the whole town | CPU; GPU for the latent-set model |
| Compare (`/arms`) | One footprint through extrusion, the height-field variants, retrieval and latent-set diffusion | GPU |
| SDF Sculptor (`/sculpt`) | Generate a building, add or carve masses, "Make it architecture", bake a mesh | CPU |
| Voxel placement (`/voxel`) | Assemble a building block by block with the validator | GPU |

Not in the demo, because the models are too large for a Space (1 GB): the sculptor's AI snap, photoreal render and
texture bake, its real-house massing source, and the dense-volume diffusion model.

## Weights and data

| repository | what is in it |
|---|---|
| [`sdfusion-massing-weights`](https://huggingface.co/danvisimhadri/sdfusion-massing-weights) | Every model this demo runs, plus the other latent-set and voxel placement checkpoints. The demo downloads what it needs at start-up. |
| [`SDFUSION`](https://huggingface.co/danvisimhadri/SDFUSION) | The earlier SDFusion line, including the dense-volume conditional diffusion model (an earlier version of our work). |
| [`sdfusion-massing-data`](https://huggingface.co/datasets/danvisimhadri/sdfusion-massing-data) | The building corpus. `real_massing_v1_paper/` is the version the paper uses. |

While these are private, running a copy of this Space needs a Hugging Face token with read access to them in the
`HF_TOKEN` secret.

| model | evidence |
|---|---|
| Height-field U-Net, 3.4M parameters | 411 held-out buildings that need carving: median surplus 0.060 (median decode), against 0.231 for extrusion. Rounded roofs. |
| Latent-set diffusion (`vecset_v4_surf`) | Often returns its input nearly unchanged. Needs the Dora-VAE codec, which the demo downloads from its authors. |
| Voxel placement validator (`runs/A`) | Passed its pilot; search against it finds exploits. |
| Part planner and building generator of the SDF Sculptor | The planner was trained on BuildingNet. |

## Training data and attribution
- 3D BAG (Netherlands), CC BY 4.0: (c) 3DBAG by tudelft3d and 3DGI.
- LoD2 North Rhine-Westphalia (Germany), dl-de/zero-2-0.
- Project PLATEAU (Japan), CC BY 4.0: data source Project PLATEAU by MLIT. These rows contain no roof geometry.
- The part planner uses BuildingNet annotations; check BuildingNet's terms before reuse.
- Dora-VAE (Seed3D), Apache-2.0: the codec's code is included under `external/Dora`.

## Licence
Not yet chosen. Ask the authors before reusing. The checkpoints are PyTorch pickle files; load only files you trust.
