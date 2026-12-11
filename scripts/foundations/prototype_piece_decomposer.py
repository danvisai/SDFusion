"""PROTOTYPE - THROWAWAY (#193). Decompose real corpus buildings into layer-locked build sequences.

Question: can real 64^3 corpus buildings be decomposed into build sequences in a piece vocabulary
(cube, cube+tetrominoes, cube+tetrominoes+slabs), canonically and losslessly, such that the sequence
replays to EXACTLY the source occupancy under the game's rules (#191): layer-locked, bottom-up,
each piece supported from the cell below OR by a filled same-layer neighbour placed before it.

Axes: occ[x, y, z], y is height (repo convention); a piece lies inside one y-layer, in the (x, z) plane.
Run:  ./venv/bin/python scripts/foundations/prototype_piece_decomposer.py --n 60 --out <json>
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import h5py
import numpy as np
from scipy import ndimage

REAL = "/scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion/data/real_massing_v1/real.h5"

# ---- piece vocabulary, all shapes as sorted tuples of (dx, dz) with min dx=dz=0 -------------
BASE = {
    "I": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "O": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "L": [(0, 0), (0, 1), (0, 2), (1, 2)],
    "T": [(0, 0), (1, 0), (2, 0), (1, 1)],
    "S": [(1, 0), (2, 0), (0, 1), (1, 1)],
}


def _norm(cells):
    mx = min(c[0] for c in cells)
    mz = min(c[1] for c in cells)
    return tuple(sorted((x - mx, z - mz) for x, z in cells))


def _orients(cells):
    out, cur = set(), list(cells)
    for _ in range(4):
        cur = [(-z, x) for x, z in cur]
        out.add(_norm(cur))
        out.add(_norm([(-x, z) for x, z in cur]))
    return sorted(out)


TETROS = [(n, o) for n, c in BASE.items() for o in _orients(c)]  # priority order: O, I, L, T, S
TETROS.sort(key=lambda t: {"O": 0, "I": 1, "L": 2, "T": 3, "S": 4}[t[0]])
SLAB_MAX = 16


def _fits(free, x, z, cells):
    for dx, dz in cells:
        xx, zz = x + dx, z + dz
        if xx >= free.shape[0] or zz >= free.shape[1] or not free[xx, zz]:
            return False
    return True


def tile_layer(layer: np.ndarray, vocab: str, flip: bool = False):
    """Greedy raster tiling of one 2D layer. Returns list of (name, cells[(x,z)...]). Always lossless
    because the cube fallback exists."""
    lay = layer[::-1, ::-1].copy() if flip else layer.copy()
    free = lay.copy()
    pieces = []
    for x in range(lay.shape[0]):
        for z in range(lay.shape[1]):
            if not free[x, z]:
                continue
            placed = None
            if vocab == "slab":
                w = 1
                while w < SLAB_MAX and x + w < lay.shape[0] and free[x + w, z]:
                    w += 1
                best, bw, bh = 0, 1, 1
                for ww in range(1, w + 1):
                    h = 1
                    while h < SLAB_MAX and z + h < lay.shape[1] and free[x:x + ww, z + h].all():
                        h += 1
                    if ww * h > best:
                        best, bw, bh = ww * h, ww, h
                if best >= 5:
                    placed = (f"slab", [(x + i, z + j) for i in range(bw) for j in range(bh)])
            if placed is None and vocab in ("tetro", "slab"):
                for name, o in TETROS:
                    # anchor on the first cell in raster order of the oriented shape
                    ax, az = o[0]
                    ox, oz = x - ax, z - az
                    if ox < 0 or oz < 0:
                        continue
                    if _fits(free, ox, oz, o):
                        placed = (name, [(ox + dx, oz + dz) for dx, dz in o])
                        break
            if placed is None:
                placed = ("cube", [(x, z)])
            for cx, cz in placed[1]:
                free[cx, cz] = False
            pieces.append(placed)
    if flip:
        n0, n1 = lay.shape
        pieces = [(n, [(n0 - 1 - x, n1 - 1 - z) for x, z in cells]) for n, cells in pieces]
    return pieces


def order_pieces(pieces, below: np.ndarray | None):
    """Order one layer's pieces by the game rules. A piece is legal if any of its cells has a filled
    cell below (below is None on the ground layer => all supported) or 4-touches an already-placed
    cell of this layer. Canonical pick = lowest raster index among legal pieces (heap, linear-ish).
    Returns (ordered, legal_choice_counts, unplaceable count)."""
    import heapq

    owner = {}
    for i, (_, cells) in enumerate(pieces):
        for c in cells:
            owner[c] = i
    legal_set, heap, done = set(), [], set()

    def mark(i):
        if i not in legal_set and i not in done:
            legal_set.add(i)
            heapq.heappush(heap, i)

    for i, (_, cells) in enumerate(pieces):
        if below is None or any(below[x, z] for x, z in cells):
            mark(i)
    ordered, branching = [], []
    while heap:
        i = heapq.heappop(heap)
        branching.append(len(legal_set))
        legal_set.discard(i)
        done.add(i)
        ordered.append(pieces[i])
        for x, z in pieces[i][1]:
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = owner.get((x + dx, z + dz))
                if j is not None:
                    mark(j)
    return ordered, branching, len(pieces) - len(ordered)


def decompose(occ: np.ndarray, vocab: str, flip: bool = False):
    seq, branching, stuck = [], [], 0
    ground = int(np.nonzero(occ.any(axis=(0, 2)))[0][0])  # lowest occupied layer sits on the ground
    for y in range(occ.shape[1]):
        layer = occ[:, y, :]
        if not layer.any():
            continue
        below = None if y == ground else occ[:, y - 1, :]
        ordered, br, s = order_pieces(tile_layer(layer, vocab, flip), below)
        seq += [(y, n, c) for n, c in ordered]
        branching += br
        stuck += s
    return seq, branching, stuck


def replay(seq, shape) -> np.ndarray:
    out = np.zeros(shape, bool)
    for y, _, cells in seq:
        for x, z in cells:
            out[x, y, z] = True
    return out


def sample_rows(h, n, seed):
    """Stratify on source_key: '' -> legacy (split by source_id), 'bw:<City>' -> BuildingWorld city."""
    rng = np.random.default_rng(seed)
    key = np.char.decode(h["source_key"][:], "utf-8")
    sid = h["source_id"][:]
    group = np.where(key == "", np.char.add("legacy", sid.astype(str)), key)
    names, counts = np.unique(group, return_counts=True)
    names = names[counts >= 2000]
    per = max(1, n // len(names))
    rows, label = [], {}
    for g in names:
        idx = np.nonzero(group == g)[0]
        pick = rng.choice(idx, min(per, len(idx)), replace=False).tolist()
        rows += pick
        for r in pick:
            label[r] = str(g)
    return sorted(rows), label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    h = h5py.File(REAL, "r")
    rows, label = sample_rows(h, a.n, a.seed)
    print(f"sampled {len(rows)} rows across {len(set(label.values()))} groups", flush=True)
    res = []
    for k, r in enumerate(rows):
        occ = np.asarray(h["sdf"][r]) <= 0
        rec = {"row": int(r), "group": label[r], "voxels": int(occ.sum()),
               "layers": int(occ.any(axis=(0, 2)).sum())}
        # floating layer-components: no cell has filled support below (cannot be built bottom-up)
        fl = 0
        ground = int(np.nonzero(occ.any(axis=(0, 2)))[0][0])
        for y in range(ground + 1, occ.shape[1]):
            lab, n = ndimage.label(occ[:, y, :])
            for c in range(1, n + 1):
                if not (occ[:, y - 1, :] & (lab == c)).any():
                    fl += 1
        rec["floating_components"] = fl
        # overhang cells: filled cells above the ground layer with EMPTY space directly below
        rec["overhang_cells"] = int((occ[:, ground + 1:, :] & ~occ[:, ground:-1, :]).sum())
        for vocab in ("cube", "tetro", "slab"):
            seq, br, stuck = decompose(occ, vocab)
            seq2, _, _ = decompose(occ, vocab, flip=True)
            exact = bool((replay(seq, occ.shape) == occ).all()) and stuck == 0
            rec[vocab] = {
                "pieces": len(seq), "exact_replay": exact, "stuck_pieces": stuck,
                "mean_legal_choices": float(np.mean(br)) if br else 0.0,
                "forced_step_frac": float(np.mean([b == 1 for b in br])) if br else 1.0,
                "piece_mix": dict(Counter(n for _, n, _ in seq)),
                "pieces_flipped_scan": len(seq2),
            }
        res.append(rec)
        if k % 10 == 0:
            print(k, rec["voxels"], {v: rec[v]["pieces"] for v in ("cube", "tetro", "slab")},
                  f"{time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"))
    print("done", len(res), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
