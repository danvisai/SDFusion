"""Side by side: per footprint the real building, one P1 build and the 16 samples of the trained policy (the W3b diversity set).
Footprints are a uniform random draw (seed 0) from the 60 diversity footprints, not chosen by outcome.

Run: python scripts/voxel_placement/render_samples.py --data <pilot> --ta <final dir> --pol <pol dir> --out <png prefix> [--rows 3]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement.analyze_generator import occupancy  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.render_generated import draw  # noqa: E402


def pairwise_diversity(grids):
    """Mean pairwise 1 - IoU, as closeness.pairwise_diversity (numpy, so this script needs no torch)."""
    g = np.stack(grids).astype(np.float64)
    inter = g @ g.T
    union = g.sum(1)[:, None] + g.sum(1)[None] - inter
    iou = inter / np.maximum(union, 1)
    n = len(g)
    return float(1.0 - (iou.sum() - np.trace(iou)) / (n * (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "ta", "pol", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--rows", type=int, default=3)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    samples = {}
    for f in sorted(Path(a.ta).glob("diversity_*of*.pkl")):
        for r in pickle.load(open(f, "rb")):
            samples.setdefault(r["building"], {})[r["sample"]] = r["blocks"]
    p1 = {r["building"]: r for r in pickle.load(open(Path(a.pol) / "gen_P_N1.pkl", "rb"))["rows"]}
    chosen = np.random.default_rng(0).choice(sorted(samples), a.rows, replace=False)
    for b in chosen:
        fcells = L.footprint_cells(ev["fp"][int(b)])
        tiles = [("REAL", p1[int(b)]["real"]), ("P1 (one build)", p1[int(b)]["blocks"])] + [(f"trained #{j}", samples[int(b)][j]) for j in range(16)]
        allb = np.vstack([t[1] for t in tiles if len(t[1])])
        xs, zs = np.nonzero(fcells)
        lo, hi = np.array([xs.min(), zs.min()]), np.array([xs.max() + 1, zs.max() + 1, int(((allb[:, 1] + allb[:, 3]) // 4).max()) + 1])
        div = pairwise_diversity([occupancy(t[1]).reshape(-1) for t in tiles[2:]])
        fig = plt.figure(figsize=(18, 14), dpi=70)
        for i, (title, blocks) in enumerate(tiles):
            ax = fig.add_subplot(3, 6, i + 1, projection="3d")
            draw(ax, fcells, blocks, (lo, hi))
            ax.set_title(f"{title}\n{len(blocks)} blocks", fontsize=10)
        fig.suptitle(f"Footprint {int(b)}: the trained policy's 16 samples, mean pairwise difference {div:.3f} (real similar buildings: 0.48)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out = f"{a.out}_{int(b)}.png"
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out, "diversity", round(div, 3))


if __name__ == "__main__":
    main()
