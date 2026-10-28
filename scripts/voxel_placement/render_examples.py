"""Render validator pilot examples: a building prefix with the real next piece and swapped pieces, each
labelled with the model's score and whether it ranked the real piece first among eight (#186).

Blocks are >= 4 voxels and 4-aligned, so each is drawn on a 16^3 grid of 4-voxel cells.

Run: ./venv/bin/python scripts/voxel_placement/render_examples.py --data <dir> --scores <npy> --out <png>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CELL = 4
G16 = 64 // CELL
PREFIX_RGBA = (0.45, 0.55, 0.70, 0.30)
REAL_RGBA = (0.10, 0.65, 0.25, 1.0)
SWAP_RGBA = (0.90, 0.45, 0.10, 1.0)


def cells(piece):
    x, y, z, s = (int(v) // CELL for v in piece)
    return slice(x, x + s), slice(y, y + s), slice(z, z + s)


def draw(ax, prefix, cand, is_real, title, bbox):
    filled = np.zeros((G16,) * 3, bool)
    color = np.zeros((G16,) * 3 + (4,))
    for p in prefix:
        filled[cells(p)] = True
        color[cells(p)] = PREFIX_RGBA
    filled[cells(cand)] = True
    color[cells(cand)] = REAL_RGBA if is_real else SWAP_RGBA
    # plot axes (x, z, height): the occupancy array is [x, y(height), z]
    ax.voxels(filled.transpose(0, 2, 1), facecolors=color.transpose(0, 2, 1, 3), edgecolor=(0, 0, 0, 0.15),
              linewidth=0.3)
    lo, hi = bbox
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(np.maximum(hi - lo, 1)))
    ax.view_init(elev=24, azim=235)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)


def pick(pid, label, score, n_rows, rng):
    """Cases with all 8 candidates: some where the model ranks the real piece first, some where it does not."""
    order = np.argsort(pid, kind="stable")
    cuts = np.nonzero(np.diff(pid[order]))[0] + 1
    right, wrong = [], []
    for idx in np.split(order, cuts):
        if len(idx) != 8 or (label[idx] == 1).sum() != 1:
            continue
        real = idx[label[idx] == 1][0]
        swaps = idx[label[idx] == 0]
        margin = score[real] - score[swaps].max()
        (right if margin > 0 else wrong).append((margin, real, swaps))
    right.sort(key=lambda t: -t[0])
    wrong.sort(key=lambda t: t[0])
    half = n_rows // 2          # uniformly random draws, not the most extreme cases
    pickr = [right[i] for i in rng.choice(len(right), half, replace=False)]
    pickw = [wrong[i] for i in rng.choice(len(wrong), n_rows - half, replace=False)]
    return pickr, pickw, len(right) / (len(right) + len(wrong))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    z = np.load(Path(a.data) / "eval.npz")
    score = np.load(a.scores)
    pid, label = z["pid"], z["label"]
    rng = np.random.default_rng(a.seed)
    right, wrong, rate = pick(pid, label, score, a.rows, rng)
    cases = [("model picks the REAL piece", c) for c in right] + [("model picks a SWAP instead", c) for c in wrong]

    fig = plt.figure(figsize=(15, 3.9 * len(cases)), dpi=90)
    fig.patch.set_facecolor("white")
    for r, (verdict, (margin, real, swaps)) in enumerate(cases):
        b, k = int(z["b"][real]), int(z["k"][real])
        start = int(z["offs"][b])
        prefix = z["pcs"][start:start + k]
        ranked = sorted([real, *swaps], key=lambda i: -score[i])
        top_swaps = [i for i in sorted(swaps, key=lambda i: -score[i])][:3]
        every = np.vstack([prefix[:, :3], z["cand"][[real, *top_swaps]][:, :3],
                           z["cand"][[real, *top_swaps]][:, :3] + z["cand"][[real, *top_swaps]][:, 3:4]])
        end = np.vstack([prefix[:, :3] + prefix[:, 3:4], z["cand"][[real, *top_swaps]][:, :3] + z["cand"][[real, *top_swaps]][:, 3:4]])
        bbox = (every.min(0) // CELL, -(-end.max(0) // CELL))        # same crop for all four panels in a row
        for c, i in enumerate([real, *top_swaps]):
            ax = fig.add_subplot(len(cases), 4, r * 4 + c + 1, projection="3d")
            rank = ranked.index(i) + 1
            kind = "REAL next piece" if i == real else f"swap (score rank {rank}/8)"
            draw(ax, prefix, z["cand"][i], i == real, f"{kind}\nscore {score[i]:+.2f}, size {int(z['cand'][i][3])}", bbox)
        fig.text(0.01, 1 - (r + 0.5) / len(cases), f"{verdict}\nbuilding {b}\n{k} blocks placed", fontsize=10,
                 va="center", rotation=0)
    fig.suptitle("Validator pilot, arm A: grey = placed blocks, green = real next piece, orange = swapped piece "
                 f"(3 highest-scored swaps shown).\nRows are random draws; the model ranks the real piece first in {rate:.0%} "
                 "of eight-way cases", fontsize=12, y=0.995)
    fig.tight_layout(rect=(0.08, 0, 1, 0.985))
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
