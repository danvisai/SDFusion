#!/usr/bin/env bash
# Assemble the Hugging Face Space in a directory: the demo app, the code it runs, paper and videos. The app fetches
# the weights from the model repository named in hf/space/app.py.
# Files keep their repository paths, so the Space is also a runnable copy of the project.
#   bash hf/build_space.sh <dest>
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=$(mkdir -p "$1" && cd "$1" && pwd)
cd "$repo"

copy() { mkdir -p "$dest/$(dirname "${2:-$1}")"; cp "$1" "$dest/${2:-$1}"; }

git ls-files scripts models scene datasets utils configs | grep -E '\.(py|yaml|yml|html|js|json|png|jpg)$' |
    while read -r f; do copy "$f"; done
find -L external/Dora -type f -name '*.py' -not -path '*/.git/*' | while read -r f; do copy "$f"; done
(cd hf/space && find . -type f -not -path '*/__pycache__/*') | while read -r f; do copy "hf/space/${f#./}" "${f#./}"; done

copy docs/research/paper/gentowns.pdf paper/gentowns.pdf
for f in town arms sculptor voxel; do copy "site/media/$f.mp4" "videos/$f.mp4"; copy "site/media/$f.webm" "videos/$f.webm"; copy "site/img/poster_$f.jpg" "videos/poster_$f.jpg"; done
