"""Download the weights a method needs from Hugging Face into this repository's layout.

  python methods/fetch_weights.py height_field        one method
  python methods/fetch_weights.py --all               every method
  python methods/fetch_weights.py --list              what each method needs

Each methods/<name>/weights.txt lists `repo  path-in-repo  size-MB`. Files already present are kept.
The weights repository is private: log in first (`hf auth login`, a read token is enough).
"""
import sys
from pathlib import Path

import paths

ROOT = paths.METHODS.parent
PUBLIC = "danvisimhadri/SDFUSION"  # the public model; its demo-serving/ folder mirrors the repo layout


def entries(method: str) -> list:
    rows = []
    for line in (paths.METHODS / method / "weights.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            repo, path, size = line.split()[:3]
            rows.append((repo, path, float(size)))
    return rows


def local_path(repo: str, path: str) -> Path:
    return ROOT / (path.split("/", 1)[1] if path.startswith("demo-serving/") else path)


def main(argv: list) -> int:
    methods = [m for m in paths.names() if (paths.METHODS / m / "weights.txt").exists()]
    if "--list" in argv:
        for m in methods:
            rows = entries(m)
            print(f"{m:20s} {len(rows):3d} files {sum(r[2] for r in rows):9.1f} MB")
        return 0
    wanted = methods if "--all" in argv else [a for a in argv if not a.startswith("-")]
    if not wanted or set(wanted) - set(methods):
        print(__doc__)
        return 2
    from huggingface_hub import hf_hub_download

    for method in wanted:
        for repo, path, size in entries(method):
            target = local_path(repo, path)
            if target.exists():
                print(f"have  {target.relative_to(ROOT)}")
                continue
            print(f"fetch {repo}:{path} ({size:.0f} MB)")
            got = Path(hf_hub_download(repo, path, local_dir=ROOT / ".hf_download"))
            target.parent.mkdir(parents=True, exist_ok=True)
            got.replace(target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
