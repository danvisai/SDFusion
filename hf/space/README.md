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

The app runs the height-field model. The videos show the town editor, the other approaches and the SDF Sculptor, and
`paper/gentowns.pdf` is the draft that compares them.

## Weights

Weights for the approaches in the Generative Towns study: generating building massing from a footprint.
Code, paper and browser demo: https://github.com/danvisai/SDFusion

| file | what it is | notes |
|---|---|---|
| `massing-heightmap/heightmap_ce.pt` | Height-field U-Net, 3.4M parameters. Inputs: footprint, height, region. | 411 held-out buildings that need carving: median surplus 0.060 (median decode), against 0.231 for extrusion. Rounded roofs. |
| `massing-vecset/vecset_v4_surf.pth` | Latent-set diffusion, served by the town editor | Needs the Dora-VAE codec, which is not redistributed here. |
| `massing-vecset/vecset_v5_surfband_step230000.pth` | Latent-set diffusion with the decoded-surface loss | Bimodal: hollows a large share of buildings. |
| `massing-vecset/monolith_v1.pth` | Monolithic baseline from the detail-composition comparison | The comparison it belongs to failed its test. |
| `voxel-placement/` | Block-by-block placement: validators (`runs/`), policies (`policy*/`, `rl/`, `tournament_rl/`), height regressor (`height_reg/`) | The validator pilot passed; policies trained against it find exploits. Code: `scripts/voxel_placement/`. |
| `sculptor/planner.pth` | Part-layout planner used by the SDF Sculptor | Trained on BuildingNet. |

The dense-volume conditional diffusion model, an earlier version of our work (`stage3a_lod2_deployed.pth`, 7.2 GB), is not
here: a Space holds at most 1 GB. Ask the authors for it.

No approach here meets all of: faithful massing, clean roofs, stable editing. These are research weights.

## Training data and attribution
- 3D BAG (Netherlands), CC BY 4.0: (c) 3DBAG by tudelft3d and 3DGI.
- LoD2 North Rhine-Westphalia (Germany), dl-de/zero-2-0.
- Project PLATEAU (Japan), CC BY 4.0: data source Project PLATEAU by MLIT. These rows contain no roof geometry.
- The part planner uses BuildingNet annotations; check BuildingNet's terms before reuse.

## Licence
Not yet chosen. Ask the authors before reusing.

## Loading
This Space is private, so clone it with an account that has access (needs `git lfs`):
```bash
git clone https://huggingface.co/spaces/danvisimhadri/GenerativeTowns
```
Then, from the code repository:
```python
from scripts.foundations import train_height_map_generator as hm
ck = hm.load_checkpoint("GenerativeTowns/massing-heightmap/heightmap_ce.pt")
net = hm.build_model(hm.head_channels(ck["objective"]), width=ck["width"])
net.load_state_dict(ck["state"])
```
These are PyTorch pickle files; load only files you trust.
