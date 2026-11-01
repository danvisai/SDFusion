"""Replay generated buildings and assert every block was legal under the support-area rule when it was placed.

Run: ./venv/bin/python scripts/voxel_placement/check_generated_legal.py --data <dir> --gen <gen_*.pkl> [--limit 60]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--limit", type=int, default=60)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    bad = total = 0
    with open(a.gen, "rb") as f:
        rows = pickle.load(f)["rows"]
    for r in rows[:a.limit]:
        fc, occ = L.footprint_cells(ev["fp"][r["building"]]), np.zeros((L.GC,) * 3, bool)
        for blk in r["blocks"]:
            legal = L.candidate_blocks(L.legal_positions(fc, occ, "area"))
            total += 1
            bad += not (legal == blk[None]).all(1).any()
            L.paint(occ, blk)
    print(f"{a.gen}: {total} blocks checked, {bad} illegal")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
