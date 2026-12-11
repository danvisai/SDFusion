"""Piece geometry for the voxel-placement validator pilot (#186).

Promoted from the throwaway #199 prototype (`scripts/foundations/prototype_datagen_pipeline.py`), whose
exact-replay and legality checks it keeps. Differences: only blocks of size >= MIN_SIZE (the coarse,
hand-placed pass of #191/#193), and `legal` works from a plain occupancy grid so a candidate can be
checked against any prefix.

Frame: every building is shifted so its bounding-box minimum is the origin ("ground- and corner-anchored").
Axes are [x, y(height), z]. Ground is y == 0.
"""
from __future__ import annotations

import random

import numpy as np

N = 64
MIN_SIZE = 4
SIZES = [s for s in (32, 16, 8, 4, 2, 1) if s >= MIN_SIZE]


def anchor(occ: np.ndarray) -> np.ndarray:
    """Shift a boolean [x, y, z] occupancy so its bounding-box minimum sits at the origin."""
    if not occ.any():
        return occ
    lo = [int(np.nonzero(occ.any(axis=tuple(a for a in range(3) if a != d)))[0][0]) for d in range(3)]
    return np.roll(occ, [-v for v in lo], axis=(0, 1, 2))


def octree_pieces(occ: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Aligned power-of-two blocks (size >= MIN_SIZE) of an already anchored occupancy. A fully filled
    block whose parent is not fully filled is one piece. Returns [(x, y, z, size)]."""
    pieces = []
    prev_full = np.array([[[occ.all()]]])
    for s in SIZES:
        n = N // s
        full = occ.reshape(n, s, n, s, n, s).sum(axis=(1, 3, 5)) == s ** 3
        parent_full = np.repeat(np.repeat(np.repeat(prev_full, 2, 0), 2, 1), 2, 2)
        for bx, by, bz in np.argwhere(full & ~parent_full):
            pieces.append((int(bx * s), int(by * s), int(bz * s), s))
        prev_full = full
    return pieces


def _owner_grid(pieces) -> np.ndarray:
    owner = np.full((N, N, N), -1, np.int32)
    for i, (x, y, z, s) in enumerate(pieces):
        owner[x:x + s, y:y + s, z:z + s] = i
    return owner


def support_enablers(pieces):
    """enablers[i] = ids that, once placed, make piece i legal (block below or lateral face neighbour);
    ground[i] = piece i sits on the ground. The rule is an OR: one enabler suffices."""
    owner = _owner_grid(pieces)
    ground = np.array([p[1] == 0 for p in pieces], bool)
    enablers = [set() for _ in pieces]

    def add(a, b):
        m = (a >= 0) & (b >= 0) & (a != b)
        for i, j in np.unique(np.stack([a[m], b[m]], 1), axis=0):
            enablers[i].add(int(j))

    add(owner[:, 1:, :].ravel(), owner[:, :-1, :].ravel())
    for ax in (0, 2):
        hi = np.take(owner, range(1, N), axis=ax).ravel()
        lo = np.take(owner, range(0, N - 1), axis=ax).ravel()
        add(hi, lo)
        add(lo, hi)
    return enablers, ground


def random_legal_order(pieces, rng: random.Random) -> list[int]:
    """Random frontier walk: a uniformly random currently-legal piece each step. Pieces never reachable
    under the support rule are not in the result."""
    enablers, ground = support_enablers(pieces)
    enabled_by = [[] for _ in pieces]
    for j, es in enumerate(enablers):
        for i in es:
            enabled_by[i].append(j)
    legal = [i for i in range(len(pieces)) if ground[i]]
    queued = set(legal)
    order = []
    while legal:
        k = rng.randrange(len(legal))
        i = legal[k]
        legal[k] = legal[-1]
        legal.pop()
        order.append(i)
        for j in enabled_by[i]:
            if j not in queued:
                queued.add(j)
                legal.append(j)
    return order


def paint(pieces) -> np.ndarray:
    """Boolean occupancy of a list of (x, y, z, size)."""
    occ = np.zeros((N, N, N), bool)
    for x, y, z, s in pieces:
        occ[x:x + s, y:y + s, z:z + s] = True
    return occ


def legal(footprint: np.ndarray, occ: np.ndarray, piece) -> tuple[bool, str]:
    """The hard-rule contract for one candidate block against a placed state: inside the grid and the
    footprint, not overlapping, and supported (ground, block below, or lateral face neighbour)."""
    x, y, z, s = piece
    if min(x, y, z) < 0 or max(x, y, z) + s > N:
        return False, "outside_grid"
    if not footprint[x:x + s, z:z + s].all():
        return False, "outside_footprint"
    if occ[x:x + s, y:y + s, z:z + s].any():
        return False, "overlap"
    if y == 0 or occ[x:x + s, y - 1, z:z + s].any():
        return True, "support"
    if (x > 0 and occ[x - 1, y:y + s, z:z + s].any()) or (x + s < N and occ[x + s, y:y + s, z:z + s].any()) \
            or (z > 0 and occ[x:x + s, y:y + s, z - 1].any()) or (z + s < N and occ[x:x + s, y:y + s, z + s].any()):
        return True, "support"
    return False, "floating"
