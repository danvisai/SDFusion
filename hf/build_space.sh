#!/usr/bin/env bash
# Assemble the Hugging Face Space in a directory: the demo app, the code it runs, weights, paper and videos.
# Files keep their repository paths, so the Space is also a runnable copy of the project.
#   bash hf/build_space.sh <dest>
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=$(mkdir -p "$1" && cd "$1" && pwd)
python=${PYTHON:-$repo/sdfusion/bin/python}
cd "$repo"

copy() { mkdir -p "$dest/$(dirname "${2:-$1}")"; cp "$1" "$dest/${2:-$1}"; }

git ls-files scripts models scene datasets utils configs | grep -E '\.(py|yaml|yml|html|js|json|png|jpg)$' |
    while read -r f; do copy "$f"; done
find -L external/Dora -type f -name '*.py' -not -path '*/.git/*' | while read -r f; do copy "$f"; done
(cd hf/space && find . -type f -not -path '*/__pycache__/*') | while read -r f; do copy "hf/space/${f#./}" "${f#./}"; done

copy docs/research/paper/gentowns.pdf paper/gentowns.pdf
for f in town arms sculptor voxel; do copy "site/media/$f.mp4" "videos/$f.mp4"; copy "site/media/$f.webm" "videos/$f.webm"; copy "site/img/poster_$f.jpg" "videos/poster_$f.jpg"; done

copy weights/massing-heightmap/heightmap_ce.pt
for f in vecset_v4_surf vecset_v5_surfband_step230000 monolith_v1; do copy "weights/massing-vecset/$f.pth"; done
for f in heightmap_ce_slope heightmap_program; do copy "outputs/height_map_generator/$f.pt"; done
copy outputs/part_layout_planner_v2/planner.pth
for f in denoiser.pth scalers.npz; do copy "outputs/recipe_param_diffusion_b6/$f"; done
# The retrieval baseline's training height fields: 279 MB as stored, a few MB compressed.
"$python" -I - outputs/height_map_generator/height_fields.npz "$dest/outputs/height_map_generator/height_fields.npz" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as z:
    np.savez_compressed(sys.argv[2], **{k: z[k] for k in z.files})
PY
# Voxel placement checkpoints live beside the repository; keep their run folders.
(cd ../vp_data && find . \( -name model.pt -o -name novelty.pt -o -name '*_s[0-9].pt' \) -not -path './smoke_run/*') |
    while read -r f; do copy "../vp_data/${f#./}" "voxel-placement/${f#./}"; done
