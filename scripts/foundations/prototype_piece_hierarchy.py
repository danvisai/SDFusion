"""PROTOTYPE - THROWAWAY (#193 follow-up). Coarse-to-fine hierarchical pieces.

Question: if pieces are big aligned blocks that can be SPLIT into smaller ones for detail, how many
pieces and split operations does a real building need at each level, and how much of the building is
explained by coarse blocks alone?

Two hierarchies over the 64^3 occupancy [x, y, z]:
  quad: aligned squares 32,16,8,4,2,1 inside each y-layer (layer-locked, 2D)
  oct : aligned cubes 32,16,8,4,2,1 in 3D (a piece may span layers)
A node that is completely filled and whose parent is not completely filled is one PLACED piece at its
size. A node that is mixed (partly filled) is a SPLIT. Empty nodes cost nothing.
"""
from __future__ import annotations

import argparse
import json

import h5py
import numpy as np

REAL = "/scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion/data/real_massing_v1/real.h5"
SIZES = [64, 32, 16, 8, 4, 2, 1]


def level_stats(occ, dims):
    """dims = axes that are blocked (2 = quad over x,z per layer; 3 = oct). Returns per-size dicts."""
    out = {}
    prev_full = None
    for s in SIZES:
        if dims == 3:
            n = 64 // s
            b = occ.reshape(n, s, n, s, n, s)
            cnt = b.sum(axis=(1, 3, 5))
            full = cnt == s ** 3
            mixed = (cnt > 0) & ~full
            vol = s ** 3
        else:
            n = 64 // s
            b = occ.reshape(n, s, 64, n, s)
            cnt = b.sum(axis=(1, 4))
            full = cnt == s * s
            mixed = (cnt > 0) & ~full
            vol = s * s
        if prev_full is None:
            placed = full
        else:
            rep = np.kron(prev_full, np.ones((2,) * dims + (1,) * (full.ndim - dims), bool)) if dims == 3 else None
            if dims == 3:
                parent_full = np.repeat(np.repeat(np.repeat(prev_full, 2, 0), 2, 1), 2, 2)
            else:
                parent_full = np.repeat(np.repeat(prev_full, 2, 0), 2, 2)
            placed = full & ~parent_full
        out[s] = {"placed": int(placed.sum()), "split": int(mixed.sum()), "vox": int(placed.sum()) * vol}
        prev_full = full
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--anchor-xz", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    h = h5py.File(REAL, "r")
    key = np.char.decode(h["source_key"][:], "utf-8")
    sid = h["source_id"][:]
    group = np.where(key == "", np.char.add("legacy", sid.astype(str)), key)
    names, counts = np.unique(group, return_counts=True)
    names = names[counts >= 2000]
    rng = np.random.default_rng(a.seed)
    per = max(1, a.n // len(names))
    rows = sorted(int(r) for g in names for r in rng.choice(np.nonzero(group == g)[0], per, replace=False))
    res = []
    for k, r in enumerate(rows):
        occ = np.asarray(h["sdf"][r]) <= 0
        y0 = int(np.nonzero(occ.any(axis=(0, 2)))[0][0])  # align block grid to the ground layer
        occ = np.concatenate([occ[:, y0:, :], np.zeros((64, y0, 64), bool)], axis=1)
        if a.anchor_xz:  # anchor the block grid to the footprint's min corner in x and z as well
            xs = np.nonzero(occ.any(axis=(1, 2)))[0]; zs = np.nonzero(occ.any(axis=(0, 1)))[0]
            occ = np.roll(occ, (-int(xs[0]), 0, -int(zs[0])), axis=(0, 1, 2))
        res.append({"row": r, "group": str(group[r]), "voxels": int(occ.sum()),
                    "quad": level_stats(occ, 2), "oct": level_stats(occ, 3)})
        if k % 20 == 0:
            print(k, flush=True)
    json.dump(res, open(a.out, "w"))
    print("done", len(res))


if __name__ == "__main__":
    main()
