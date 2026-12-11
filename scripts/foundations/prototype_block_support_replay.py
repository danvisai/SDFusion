"""PROTOTYPE - THROWAWAY (#193 follow-up). Does the 3D-block support rule replay real buildings?

Rule under test (owner, 2026-09-25): a block is legal to place if it sits on the ground (its bottom face is
on the lowest occupied layer), OR some cell of its bottom face has an already placed block directly below,
OR it face-touches (4 lateral faces, not the top) an already placed block. Pieces are the aligned power-of-two
octree blocks (see prototype_piece_hierarchy.py), sizes 32..1.

Two graphs: ALL pieces (coarse + fine), and COARSE-ONLY (size >= 4): the pass the human hand-places, when the
fine cells that might hold a block up are not there yet.
"""
from __future__ import annotations

import argparse
import json

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

REAL = "/scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion/data/real_massing_v1/real.h5"
SIZES = [32, 16, 8, 4, 2, 1]


def octree_owner(occ):
    """Return owner[x,y,z] = piece id (-1 empty), sizes[id], ymin[id]."""
    owner = np.full(occ.shape, -1, np.int32)
    sizes, ymin = [], []
    prev_full = None
    # size 64 block can only be full if everything is; treat as part of 32 level (rare)
    prev_full = np.array([[[occ.all()]]])
    for s in SIZES:
        n = 64 // s
        cnt = occ.reshape(n, s, n, s, n, s).sum(axis=(1, 3, 5))
        full = cnt == s ** 3
        parent_full = np.repeat(np.repeat(np.repeat(prev_full, 2, 0), 2, 1), 2, 2)
        placed = full & ~parent_full
        for bx, by, bz in np.argwhere(placed):
            pid = len(sizes)
            owner[bx * s:(bx + 1) * s, by * s:(by + 1) * s, bz * s:(bz + 1) * s] = pid
            sizes.append(s)
            ymin.append(by * s)
        prev_full = full
    return owner, np.array(sizes), np.array(ymin)


def edges(owner, keep):
    """Directed edges j -> i meaning 'if j is placed, i may become legal'."""
    src, dst = [], []

    def add(a, b, both):
        m = (a >= 0) & (b >= 0) & (a != b) & keep[np.maximum(a, 0)] & keep[np.maximum(b, 0)]
        a, b = a[m], b[m]
        pairs = np.unique(np.stack([a, b], 1), axis=0)
        # a is above/next to b. i=a is supported by j=b; if both, symmetric.
        src.extend(pairs[:, 1]); dst.extend(pairs[:, 0])
        if both:
            src.extend(pairs[:, 0]); dst.extend(pairs[:, 1])

    add(owner[:, 1:, :].ravel(), owner[:, :-1, :].ravel(), False)          # i above j: j supports i
    add(owner[1:, :, :].ravel(), owner[:-1, :, :].ravel(), True)           # lateral x, both directions
    add(owner[:, :, 1:].ravel(), owner[:, :, :-1].ravel(), True)           # lateral z, both directions
    return np.array(src, np.int64), np.array(dst, np.int64)


def reach(n, keep, src, dst, ground):
    ids = np.nonzero(keep)[0]
    g = [i for i in ids if ground[i]]
    if not g:
        return np.zeros(n, bool)
    # virtual source node n connects to ground pieces
    s = np.concatenate([src, np.full(len(g), n)]); d = np.concatenate([dst, np.array(g)])
    m = coo_matrix((np.ones(len(s)), (s, d)), shape=(n + 1, n + 1)).tocsr()
    order = breadth_first_order(m, n, directed=True, return_predecessors=False)
    r = np.zeros(n + 1, bool); r[order] = True
    return r[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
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
        y0 = int(np.nonzero(occ.any(axis=(0, 2)))[0][0])
        # align the block grid to the building's ground layer (block grid origin = ground)
        occ = np.concatenate([occ[:, y0:, :], np.zeros((64, y0, 64), bool)], axis=1)
        y0 = 0
        owner, sizes, ymin = octree_owner(occ)
        n = len(sizes)
        ground = ymin == y0
        rec = {"row": r, "group": str(group[r]), "voxels": int(occ.sum()), "pieces": int(n)}
        for name, keep in (("all", np.ones(n, bool)), ("coarse", sizes >= 4)):
            src, dst = edges(owner, keep)
            ok = reach(n, keep, src, dst, ground)
            tot = int(keep.sum())
            rec[name] = {"pieces": tot, "reachable": int((ok & keep).sum()),
                         "unreachable_vox": int((sizes[keep & ~ok] ** 3).sum())}
        res.append(rec)
        if k % 20 == 0:
            print(k, rec["all"], rec["coarse"], flush=True)
    json.dump(res, open(a.out, "w"))
    print("done", len(res))


if __name__ == "__main__":
    main()
