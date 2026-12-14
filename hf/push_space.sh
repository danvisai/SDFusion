#!/usr/bin/env bash
# Publish the Hugging Face Space (see build_space.sh), using git's saved credential.
#   bash hf/push_space.sh [clone-dir]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:-$repo/../hf-space}
[ -d "$dir/.git" ] || git clone https://huggingface.co/spaces/danvisimhadri/GenerativeTowns "$dir"
git -C "$dir" pull --ff-only
git -C "$dir" lfs install --local
git -C "$dir" rm -rq --ignore-unmatch . # rebuild from scratch, so files removed here disappear there too
git -C "$dir" checkout HEAD -- .gitattributes
git -C "$dir" lfs track '*.pt' '*.pth' '*.onnx' '*.mp4' '*.webm' '*.pdf' '*.npz' '*.png' '*.jpg'
bash "$repo/hf/build_space.sh" "$dir" # a Space holds at most 1 GB
git -C "$dir" add -A
git -C "$dir" diff --cached --quiet || git -C "$dir" commit -q -m "Update the demo from the code repository"
git -C "$dir" push
