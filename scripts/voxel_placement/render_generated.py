"""Render real vs generated buildings for the generator test (#186): per row one footprint, columns real / G_1 /
G_512 (and any other --arms). Uniform random draws (seed 0), not selected by outcome.

Run: ./venv/bin/python scripts/voxel_placement/render_generated.py --data <dir> --gen <dir> --out <png>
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
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_generator import occupancy, stats  # noqa: E402

BLUE, TAN = (0.35, 0.50, 0.75, 1.0), (0.93, 0.88, 0.75, 1.0)


def draw(ax, fcells, blocks, bbox):
    occ = occupancy(blocks)
    filled = np.zeros((L.GC, L.GC, L.GC + 1), bool)                 # plot axes (x, z, height + 1); layer 0 = footprint
    color = np.zeros(filled.shape + (4,))
    filled[:, :, 0], color[:, :, 0] = fcells, TAN
    occ_p = occ.transpose(0, 2, 1)
    filled[:, :, 1:] |= occ_p
    fac = 0.75 + 0.25 * np.arange(L.GC)[None, None, :] / L.GC          # a little lighter with height
    rgba = np.empty(occ_p.shape + (4,))
    rgba[..., :3] = np.array(BLUE[:3]) * fac[..., None]
    rgba[..., 3] = 1.0
    color[:, :, 1:][occ_p] = rgba[occ_p]
    ax.voxels(filled, facecolors=color, edgecolor=(0, 0, 0, 0.25), linewidth=0.25)
    lo, hi = bbox
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(0, hi[2])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2]))
    ax.view_init(elev=24, azim=235)
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="1,512")
    ap.add_argument("--cols", default="", help="Label=path.pkl,... instead of --arms (columns after the real building)")
    ap.add_argument("--rows", type=int, default=6)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    if a.cols:
        named = [c.rsplit("=", 1) for c in a.cols.split(",")]
        arms = [label for label, _ in named]
        gens = {label: {r["building"]: r for r in pickle.load(open(path, "rb"))["rows"]} for label, path in named}
    else:
        arms = [int(n) for n in a.arms.split(",")]
        gens = {n: {r["building"]: r for r in pickle.load(open(Path(a.gen) / f"gen_N{n}.pkl", "rb"))["rows"]} for n in arms}
    base = pickle.load(open(Path(a.gen) / "gen_N0.pkl", "rb"))["rows"]
    rng = np.random.default_rng(0)
    rows = [base[i] for i in rng.choice(len(base), a.rows, replace=False)]
    fig = plt.figure(figsize=(5 * (1 + len(arms)), 4.2 * len(rows)), dpi=80)
    fig.patch.set_facecolor("white")
    for r, row in enumerate(rows):
        b = row["building"]
        fcells = L.footprint_cells(ev["fp"][b])
        cols = [("REAL building", row["real"])] + [(n if isinstance(n, str) else (f"best of {n} (N={n})" if n > 1 else "random legal (N=1)"), gens[n][b]["blocks"]) for n in arms]
        allb = np.vstack([c[1] for c in cols if len(c[1])])
        xs, zs = np.nonzero(fcells)
        lo = np.array([xs.min(), zs.min()])
        hi = np.array([xs.max() + 1, zs.max() + 1, int(((allb[:, 1] + allb[:, 3]) // 4).max()) + 1])
        for c, (title, blocks) in enumerate(cols):
            ax = fig.add_subplot(len(rows), len(cols), r * len(cols) + c + 1, projection="3d")
            draw(ax, fcells, blocks, (lo, hi))
            s = stats(blocks, fcells)
            ax.set_title(f"{title}\n{len(blocks)} blocks, height {s[0]:.0f}, parts {s[2]:.0f}, ground share {s[6]:.2f}", fontsize=10)
    fig.suptitle("Same footprint and same volume: real vs placed by best-of-N (random footprints, not selected by outcome)", fontsize=12, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
