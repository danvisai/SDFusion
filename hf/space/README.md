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

## Files

Code and weights keep their paths from the code repository, so this Space is also a runnable copy of it.

| weights | what it is | notes |
|---|---|---|
| `weights/massing-heightmap/heightmap_ce.pt` | Height-field U-Net, 3.4M parameters | 411 held-out buildings that need carving: median surplus 0.060 (median decode), against 0.231 for extrusion. Rounded roofs. |
| `outputs/height_map_generator/heightmap_ce_slope.pt`, `heightmap_program.pt` | Slope-trained and typed-program variants | |
| `outputs/height_map_generator/height_fields.npz` | Training height fields, the retrieval baseline's bank | Derived from the data below. |
| `weights/massing-vecset/vecset_v4_surf.pth` | Latent-set diffusion, used by the demo | Often returns its input nearly unchanged. Needs the Dora-VAE codec, which the demo downloads from its authors. |
| `weights/massing-vecset/vecset_v5_surfband_step230000.pth` | Latent-set diffusion with the decoded-surface loss | Bimodal: hollows a large share of buildings. |
| `weights/massing-vecset/monolith_v1.pth` | Monolithic baseline from the detail-composition comparison | The comparison it belongs to failed its test. |
| `voxel-placement/` | Validators (`runs/`), policies, height regressor | The validator pilot passed; policies trained against it find exploits. The demo uses `runs/A`. |
| `outputs/part_layout_planner_v2/planner.pth` | Part-layout planner of the SDF Sculptor | Trained on BuildingNet. |
| `outputs/recipe_param_diffusion_b6/` | The sculptor's starting-building generator | |

The dense-volume conditional diffusion model, an earlier version of our work
(`stage3a_lod2_deployed.pth`, 7.2 GB), is not here. Ask the authors for it.

## Training data and attribution
- 3D BAG (Netherlands), CC BY 4.0: (c) 3DBAG by tudelft3d and 3DGI.
- LoD2 North Rhine-Westphalia (Germany), dl-de/zero-2-0.
- Project PLATEAU (Japan), CC BY 4.0: data source Project PLATEAU by MLIT. These rows contain no roof geometry.
- The part planner uses BuildingNet annotations; check BuildingNet's terms before reuse.
- Dora-VAE (Seed3D), Apache-2.0: the codec's code is included under `external/Dora`.

## Licence
Not yet chosen. Ask the authors before reusing. The checkpoints are PyTorch pickle files; load only files you trust.
