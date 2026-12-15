"""Every local import of a method must be reachable from its folder, common and its DEPENDS list.

Run: python methods/check_boundaries.py          fail if a method needs a folder it does not declare
     python methods/check_boundaries.py --write  regenerate the DEPENDS files from the imports
"""
import ast
import sys
from pathlib import Path

import paths

LIBRARY = ("models", "datasets", "utils", "scene", "configs")  # packages inside common/


def modules() -> dict:
    """module name as imported -> (folder, file)."""
    found = {}
    for folder in sorted(p for p in paths.METHODS.iterdir() if p.is_dir() and p.name != "__pycache__"):
        for f in folder.rglob("*.py"):
            parts = f.relative_to(folder).with_suffix("").parts
            parts = parts[:-1] if parts[-1] == "__init__" else parts
            if parts:
                found[".".join(parts)] = (folder.name, f)
    return found


def imports(f: Path) -> set:
    out = set()
    for n in ast.walk(ast.parse(f.read_text())):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module)
            out.update(f"{n.module}.{a.name}" for a in n.names)
    return out


def needed(method: str, found: dict) -> set:
    """Folders reachable from the method's own files, following imports."""
    todo = [f for f in (paths.METHODS / method).rglob("*.py")]
    seen, folders = set(todo), set()
    while todo:
        f = todo.pop()
        # these two import one method's model or dataset class by name, only when asked for it
        if f.stem in ("base_model", "base_dataset"):
            continue
        for name in imports(f):
            if name in found:
                folder, target = found[name]
                folders.add(folder)
                if target not in seen:
                    seen.add(target)
                    todo.append(target)
    return folders - {method, "common"}


def main() -> int:
    found, bad = modules(), 0
    for method in sorted(p.name for p in paths.METHODS.iterdir() if p.is_dir() and p.name != "__pycache__"):
        need = sorted(needed(method, found))
        file = paths.METHODS / method / "DEPENDS"
        if "--write" in sys.argv:
            file.write_text("# folders under methods/ this one imports from, besides common\n" + "".join(f"{n}\n" for n in need))
        missing = sorted(set(need) - set(paths.depends(method)))
        bad += bool(missing)
        print(f"{method:20s} needs {', '.join(need) or '-'}" + (f"   UNDECLARED: {', '.join(missing)}" if missing else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
