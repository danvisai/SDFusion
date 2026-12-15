"""Which folders a method imports from: common, itself, and what its DEPENDS file lists.

methods/run uses this; so does anything that composes several methods in one process (the demo app).
"""
from pathlib import Path

METHODS = Path(__file__).resolve().parent


def names() -> list:
    return sorted(p.name for p in METHODS.iterdir() if (p / "DEPENDS").is_file())


def depends(method: str) -> list:
    lines = (METHODS / method / "DEPENDS").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def paths(*methods: str) -> list:
    """sys.path entries for these methods, without duplicates.

    The repository root comes last: third-party code is vendored under external/ and imported as a package.
    """
    wanted = ["common"]
    for method in methods:
        wanted += [method, *depends(method)]
    return [*(str(METHODS / name) for name in dict.fromkeys(wanted)), str(METHODS.parent)]


if __name__ == "__main__":  # for shell scripts: export PYTHONPATH="$(python3 methods/paths.py latent_set)"
    import os
    import sys

    print(os.pathsep.join(paths(*sys.argv[1:])))
