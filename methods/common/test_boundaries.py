"""The folder boundaries hold: each method imports only common, itself and what its DEPENDS file lists,
and common imports no method."""
import subprocess
import sys
from pathlib import Path

METHODS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(METHODS))
import check_boundaries  # noqa: E402
import paths  # noqa: E402


def main() -> int:
    found, failures = check_boundaries.modules(), []
    for method in sorted(p.name for p in METHODS.iterdir() if p.is_dir() and p.name != "__pycache__"):
        need = check_boundaries.needed(method, found)
        declared = set(paths.depends(method))
        if need - declared:
            failures.append(f"{method} imports {sorted(need - declared)} without declaring it in DEPENDS")
        if declared - need:
            failures.append(f"{method} declares {sorted(declared - need)} in DEPENDS but does not import it")
    if check_boundaries.needed("common", found):
        failures.append(f"common imports methods: {sorted(check_boundaries.needed('common', found))}")
    for f in failures:
        print("FAIL", f)
    print(f"{len(failures)} boundary problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
