"""Upload the project's own weights to a Hugging Face model repository.

    hf auth login                                  # once, with a write token
    python hf/upload.py <user>/generative-towns               # creates a PRIVATE repo
    python hf/upload.py <user>/generative-towns --large       # also the 7.7 GB dense-volume model
    python hf/upload.py <user>/generative-towns --public      # visible to everyone

Third-party weights (Dora-VAE, the SDFusion VQ-VAE release, SDXL) are deliberately not uploaded.
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[1]
FILES = {  # path in the Hub repo -> path in this checkout
    "README.md": "hf/README.md",
    "massing-heightmap/heightmap_ce.pt": "weights/massing-heightmap/heightmap_ce.pt",
    "massing-vecset/vecset_v4_surf.pth": "weights/massing-vecset/vecset_v4_surf.pth",
    "massing-vecset/vecset_v5_surfband_step230000.pth": "weights/massing-vecset/vecset_v5_surfband_step230000.pth",
    "massing-vecset/monolith_v1.pth": "weights/massing-vecset/monolith_v1.pth",
    "sculptor/planner.pth": "outputs/part_layout_planner_v2/planner.pth",
}
LARGE = {"massing-vecset/stage3a_lod2_deployed.pth": "weights/massing-vecset/stage3a_lod2_deployed.pth"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id")
    ap.add_argument("--large", action="store_true")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="list what would be uploaded, then stop")
    a = ap.parse_args()

    files = {**FILES, **(LARGE if a.large else {})}
    missing = [src for src in files.values() if not (REPO / src).is_file()]
    for dst, src in files.items():
        size = (REPO / src).stat().st_size / 1e6 if src not in missing else 0
        print(f"{'MISSING' if src in missing else f'{size:8.1f} MB'}  {src} -> {dst}")
    if missing:
        return 1
    if a.dry_run:
        return 0

    api = HfApi()
    api.create_repo(a.repo_id, private=not a.public, exist_ok=True)
    if a.public:  # create_repo leaves an existing repo's visibility alone
        api.update_repo_settings(a.repo_id, private=False)
    for dst, src in files.items():
        api.upload_file(path_or_fileobj=str(REPO / src), path_in_repo=dst, repo_id=a.repo_id)
    print(f"done: https://huggingface.co/{a.repo_id} ({'public' if a.public else 'private'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
