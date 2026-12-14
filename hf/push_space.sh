#!/usr/bin/env bash
# Publish the demo app, weights, paper and videos to the Hugging Face Space, using git's saved credential.
#   bash hf/push_space.sh [clone-dir]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:-$repo/../hf-space}
[ -d "$dir/.git" ] || git clone https://huggingface.co/spaces/danvisimhadri/GenerativeTowns "$dir"
cd "$dir"
git pull --ff-only
git lfs install --local
git lfs track '*.pt' '*.pth' '*.onnx' '*.mp4' '*.pdf'

copy() { mkdir -p "$(dirname "$2")"; cp "$repo/$1" "$2"; }
for f in README.md app.py geometry.py requirements.txt; do copy "hf/space/$f" "$f"; done
copy site/demo/model.onnx model.onnx
copy docs/research/paper/gentowns.pdf paper/gentowns.pdf
for f in town arms sculptor; do copy "site/media/$f.mp4" "videos/$f.mp4"; done
copy weights/massing-heightmap/heightmap_ce.pt massing-heightmap/heightmap_ce.pt
for f in vecset_v4_surf vecset_v5_surfband_step230000 monolith_v1; do
    copy "weights/massing-vecset/$f.pth" "massing-vecset/$f.pth"
done
copy outputs/part_layout_planner_v2/planner.pth sculptor/planner.pth
# Voxel placement checkpoints live beside the repository; keep their run folders.
(cd "$repo/../vp_data" && find . \( -name model.pt -o -name novelty.pt -o -name '*_s[0-9].pt' \) -not -path './smoke_run/*') |
    while read -r f; do copy "../vp_data/${f#./}" "voxel-placement/${f#./}"; done

# A Space holds at most 1 GB, so the 7.2 GB dense-volume model is not part of it.
git add -A
git diff --cached --quiet || git commit -q -m "Add the height-field demo, weights, paper and videos"
git push
