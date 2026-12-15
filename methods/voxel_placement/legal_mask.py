"""Vectorised legal-move mask for the placement game (#186 generator test).

Same rules as geometry.legal, on the 16^3 grid of 4-voxel cells (blocks are >= 4 and aligned, so every block is a
whole number of cells): inside the footprint, no overlap, supported by ground, a block below, or a lateral face
neighbour. Checked against geometry.legal by test_legal_mask.py.
"""
from __future__ import annotations

import numpy as np

GC = 16                       # cells per axis
TAPER_MIN = 0.2               # rule "taper": a block's supporting layer must hold this share of the ground layer's cells
COVER_FIRST = 0.9             # rule "cover": nothing above the ground layer until this share of the footprint is built on
SIZES = (1, 2, 4, 8)          # block sizes in cells (4, 8, 16, 32 voxels)


def footprint_cells(fp):
    """[64, 64] voxel footprint -> [16, 16] cells that are entirely inside it (the only cells a block may use)."""
    return fp.reshape(GC, 4, GC, 4).all(axis=(1, 3))


def _sat3(occ):
    s = np.zeros((GC + 1,) * 3, np.int32)
    s[1:, 1:, 1:] = occ.astype(np.int32).cumsum(0).cumsum(1).cumsum(2)
    return s


def _box(s, x0, x1, y0, y1, z0, z1):
    return (s[x1, y1, z1] - s[x0, y1, z1] - s[x1, y0, z1] - s[x1, y1, z0]
            + s[x0, y0, z1] + s[x0, y1, z0] + s[x1, y0, z0] - s[x0, y0, z0])


def legal_positions(fcells, occ, rule="pilot"):
    """{size_in_cells: int array [n, 3] of (i, j, k) cell positions}, aligned to the size, that are legal.

    rule "pilot": ground, a block below, or a lateral face neighbour (geometry.legal).
    rule "area": ground, or at least half of the block's base cells have an occupied cell directly below (the
    reward-mitigation support-area rule; lateral neighbours no longer support a block).
    rule "cover": the area rule, and no block above the ground layer until COVER_FIRST of the footprint cells are built
    on at ground level (real buildings cover 0.96 to 1.0 of their footprint at the 1st percentile).
    rule "taper": the cover rule, and a block above the ground layer needs the layer directly below its base to hold at
    least TAPER_MIN of the ground layer's cells, so no spire can stand on a thin column (96.3% of real buildings satisfy
    this in every layer)."""
    s3 = _sat3(occ)
    s2 = np.zeros((GC + 1, GC + 1), np.int32)
    s2[1:, 1:] = fcells.astype(np.int32).cumsum(0).cumsum(1)
    covered = rule in ("cover", "taper") and (occ[:, 0, :] & fcells).sum() >= COVER_FIRST * fcells.sum()
    layer = occ.sum((0, 2))                                  # occupied cells per height layer
    out = {}
    for s in SIZES:
        n = GC // s
        g = np.arange(n) * s
        I, J, K = np.meshgrid(g, g, g, indexing="ij")
        inside = (s2[I + s, K + s] - s2[I, K + s] - s2[I + s, K] + s2[I, K]) == s * s
        free = _box(s3, I, I + s, J, J + s, K, K + s) == 0
        below = (J > 0) & (_box(s3, I, I + s, np.maximum(J - 1, 0), J, K, K + s) > 0)
        left = (I > 0) & (_box(s3, np.maximum(I - 1, 0), I, J, J + s, K, K + s) > 0)
        right = (I + s < GC) & (_box(s3, I + s, np.minimum(I + s + 1, GC), J, J + s, K, K + s) > 0)
        back = (K > 0) & (_box(s3, I, I + s, J, J + s, np.maximum(K - 1, 0), K) > 0)
        front = (K + s < GC) & (_box(s3, I, I + s, J, J + s, K + s, np.minimum(K + s + 1, GC)) > 0)
        if rule == "pilot":
            ok = inside & free & ((J == 0) | below | left | right | back | front)
        elif rule == "area":
            base = _box(s3, I, I + s, np.maximum(J - 1, 0), J, K, K + s)          # occupied cells just below
            ok = inside & free & ((J == 0) | ((J > 0) & (2 * base >= s * s)))
        elif rule == "cover":
            base = _box(s3, I, I + s, np.maximum(J - 1, 0), J, K, K + s)
            ok = inside & free & ((J == 0) | ((J > 0) & (2 * base >= s * s) & covered))
        elif rule == "taper":
            base = _box(s3, I, I + s, np.maximum(J - 1, 0), J, K, K + s)
            wide = layer[np.maximum(J - 1, 0)] >= TAPER_MIN * layer[0]
            ok = inside & free & ((J == 0) | ((J > 0) & (2 * base >= s * s) & covered & wide))
        else:
            raise ValueError(rule)
        out[s] = np.stack([I[ok], J[ok], K[ok]], axis=1)
    return out


def candidate_blocks(pos):
    """legal_positions output -> one [m, 4] int16 array of (x, y, z, size) blocks in voxels, all sizes together."""
    parts = [np.concatenate([pos[s] * 4, np.full((len(pos[s]), 1), s * 4)], axis=1) for s in SIZES if len(pos[s])]
    return np.concatenate(parts).astype(np.int16) if parts else np.zeros((0, 4), np.int16)


def paint(occ, block):
    """Mark one placed block (x, y, z, size in voxels, 4-aligned) in a [16, 16, 16] cell occupancy, in place."""
    x, y, z, s = (int(v) // 4 for v in block)
    occ[x:x + s, y:y + s, z:z + s] = True


def occupancy(pieces):
    """Placed blocks (x, y, z, size in voxels, 4-aligned) -> [16, 16, 16] cell occupancy."""
    occ = np.zeros((GC,) * 3, bool)
    for block in pieces:
        paint(occ, block)
    return occ
