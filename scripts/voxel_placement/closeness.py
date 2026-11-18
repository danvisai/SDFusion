"""Closeness to real buildings (#186 tournament step): the win condition R of the tournament pre-registration.

Pre-registration: docs/wayfinding/voxel-placement/tournament-preregistration.md

For a footprint, the K = 50 train buildings with the highest 16 x 16 footprint IoU under the best of the 8 vertical-axis symmetries are the
targets; the symmetry that aligns the footprints is applied to the target's 3D grid. A training footprint's own building is excluded.
R = max over the targets of the 3D IoU between the finished building and the aligned target, both painted on the 16^3 coarse grid.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement.corpus_lookup import G, paint, symmetries  # noqa: E402

K = 50
NEAR_COPY = 0.90


def footprint16(fp):
    """[N, 64, 64] voxel footprints -> [N, 16, 16] cells touched by it (same reduction as corpus_lookup_matched.fp16)."""
    return fp.reshape(len(fp), G, 4, G, 4).any(axis=(2, 4))


def fp_variants(fp16):
    """[N, 16, 16] -> [N, 8, 256] under the same 8 symmetries as corpus_lookup.symmetries applies to the 3D grids (x = axis 0, z = axis 1)."""
    out = np.zeros((len(fp16), 8, G * G), np.float32)
    for n, f in enumerate(fp16):
        j = 0
        for flip in (False, True):
            h = f[::-1] if flip else f
            for k in range(4):
                out[n, j] = np.rot90(h, k, axes=(0, 1)).reshape(-1)
                j += 1
    return out


def grid_of(pieces):
    """Occupancy of a block list ([n, 4] voxel x, y, z, size) on the 16^3 grid, flattened to 4096 bools."""
    return paint(np.asarray(pieces, dtype=np.int64)).reshape(-1)


def is_prism(grid):
    """Amendment 2: the occupancy equals the extrusion of its own occupied columns from y = 0 to one height (the tallest column)."""
    g = np.asarray(grid).reshape(G, G, G).astype(bool)
    if not g.any():
        return False
    ref = g.any(1)[:, None, :] & (np.arange(G)[None, :, None] < g.sum(1).max())
    return bool((g == ref).all())


def iou_matrix(a, b):
    """a [A, V], b [B, V] 0/1 -> [A, B] IoU (0 where both are empty)."""
    inter = a @ b.T
    union = a.sum(1, keepdim=True) + b.sum(1)[None] - inter
    return inter / union.clamp(min=1)


METRICS = ("iou", "s", "p", "h")          # Amendment 1: IoU, surface F1 (tol 1), side-silhouette IoU, height-profile similarity


def _cube(g):
    return g.reshape(-1, G, G, G).bool()


def surface_cells(g):
    """[N, 4096] -> [N, 4096] float: occupied cells with at least one empty face neighbour. Below y = 0 counts as occupied (the ground), every
    other out-of-grid neighbour as empty."""
    c = _cube(g)
    pad = torch.zeros((len(c), G + 2, G + 2, G + 2), dtype=torch.bool, device=c.device)
    pad[:, 1:-1, 1:-1, 1:-1] = c
    pad[:, :, 0, :] = True                                           # ground plane under y = 0 (padded y index 0)
    inner = (pad[:, :-2, 1:-1, 1:-1] & pad[:, 2:, 1:-1, 1:-1] & pad[:, 1:-1, :-2, 1:-1] & pad[:, 1:-1, 2:, 1:-1]
             & pad[:, 1:-1, 1:-1, :-2] & pad[:, 1:-1, 1:-1, 2:])
    return (c & ~inner).reshape(len(c), -1).float()


def dilate1(m):
    """Chebyshev radius 1 dilation of [N, 4096] 0/1 grids."""
    x = m.reshape(-1, 1, G, G, G)
    return torch.nn.functional.max_pool3d(x, 3, 1, 1).reshape(len(m), -1)


def surface_f1(g, t):
    """[B, V] x [K, V] -> [B, K] surface F1 with tolerance 1 cell."""
    gs, ts = surface_cells(g), surface_cells(t)
    prec = (gs @ dilate1(ts).T) / gs.sum(1, keepdim=True).clamp(min=1)        # share of G's surface near T's
    rec = (dilate1(gs) @ ts.T) / ts.sum(1)[None].clamp(min=1)                 # share of T's surface near G's
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-9)
    ok = (gs.sum(1) > 0)[:, None] & (ts.sum(1) > 0)[None]
    return torch.where(ok, f1, torch.zeros_like(f1))


def silhouette_iou(g, t):
    """[B, V] x [K, V] -> [B, K] mean IoU of the projections along x and along z."""
    cg, ct = _cube(g), _cube(t)
    out = 0
    for ax in (1, 3):                                                         # dims are (n, x, y, z): collapse x, then z
        out = out + iou_matrix(cg.any(ax).reshape(len(cg), -1).float(), ct.any(ax).reshape(len(ct), -1).float())
    return out / 2


def height_profile(g, t):
    """[B, V] x [K, V] -> [B, K] 1 - mean over columns non-empty in either building of |h_G - h_T| / 16, h = 1 + highest occupied y."""
    def heights(x):
        c = _cube(x)
        y = torch.arange(1, G + 1, device=c.device)[None, None, :, None]
        return (c.float() * y).amax(2).reshape(len(c), -1)                    # [n, 256]
    hg, ht = heights(g), heights(t)
    l1 = torch.cdist(hg, ht, p=1) / G
    og, ot = (hg > 0).float(), (ht > 0).float()
    union = og.sum(1, keepdim=True) + ot.sum(1)[None] - og @ ot.T
    ok = (og.sum(1) > 0)[:, None] & (ot.sum(1) > 0)[None]                      # an empty building is never close to anything
    return torch.where(ok, 1 - l1 / union.clamp(min=1), torch.zeros_like(l1))


def metric_matrix(name, g, t):
    """[B, K] closeness of every building in g to every target in t under one of METRICS (1 = identical)."""
    return {"iou": iou_matrix, "s": surface_f1, "p": silhouette_iou, "h": height_profile}[name](g, t)


class Corpus:
    """The train buildings as 16^3 grids, with footprint-matched target sets and near-copy lookup."""

    def __init__(self, train, dev="cuda"):
        self.dev = dev
        offs, pcs = train["offs"], train["pcs"]
        self.n = len(offs) - 1
        self.grids = np.zeros((self.n, G ** 3), bool)
        for b in range(self.n):
            self.grids[b] = grid_of(pcs[offs[b]:offs[b + 1]])
        self.fp_var = torch.from_numpy(fp_variants(footprint16(train["fp"])).reshape(-1, G * G)).to(dev)     # [n * 8, 256]
        self.fp_sum = self.fp_var.sum(1)
        self._all = None

    def targets(self, fp, exclude=None, k=K):
        """(building index [k], symmetry [k]) of the k best footprint IoU train buildings for one [64, 64] footprint.
        exclude: a train building index that must not be a target (the footprint's own building)."""
        e = torch.from_numpy(footprint16(fp[None])[0].reshape(-1).astype(np.float32)).to(self.dev)
        inter = self.fp_var @ e
        iou = (inter / (e.sum() + self.fp_sum - inter).clamp(min=1)).reshape(self.n, 8)
        best, sym = iou.max(1)
        if exclude is not None:
            best[int(exclude)] = -1.0
        top = best.topk(k).indices
        return top.cpu().numpy(), sym[top].cpu().numpy()

    def target_grids(self, idx, sym):
        """[k, 4096] aligned target grids (each target's 3D grid under the symmetry that aligned its footprint)."""
        out = np.zeros((len(idx), G ** 3), np.float32)
        for i, (b, s) in enumerate(zip(idx, sym)):
            out[i] = symmetries(self.grids[int(b)].reshape(G, G, G))[int(s)].reshape(-1)
        return torch.from_numpy(out).to(self.dev)

    def closeness(self, grids, tgt, metric="iou"):
        """R of each finished building ([B, 4096] bool/float) against one target set tgt [k, 4096]: (R [B], argmax target [B])."""
        g = torch.as_tensor(np.asarray(grids, np.float32), device=self.dev)
        return _max(metric_matrix(metric, g, tgt))

    def near_copy(self, grids, chunk=64):
        """Max IoU of each building to ANY train building under the 8 symmetries (all n * 8 variants)."""
        if self._all is None:
            allv = np.zeros((self.n * 8, G ** 3), np.float32)
            for b in range(self.n):
                for j, s in enumerate(symmetries(self.grids[b].reshape(G, G, G))):
                    allv[b * 8 + j] = s.reshape(-1)
            self._all = torch.from_numpy(allv).to(self.dev)
        g = torch.as_tensor(np.asarray(grids, np.float32), device=self.dev)
        out = []
        for s in range(0, len(g), chunk):
            x = g[s:s + chunk]
            inter = x @ self._all.T
            union = x.sum(1, keepdim=True) + self._all.sum(1)[None] - inter
            out.append((inter / union.clamp(min=1)).max(1).values.cpu())
        return torch.cat(out).numpy()


def _max(m):
    v, i = m.max(1)
    return v.cpu().numpy(), i.cpu().numpy()


def pairwise_diversity(grids):
    """Mean pairwise 1 - IoU among a set of buildings [n, 4096] (n >= 2)."""
    g = torch.as_tensor(np.asarray(grids, np.float32))
    m = iou_matrix(g, g)
    n = len(g)
    return float(1.0 - (m.sum() - m.diag().sum()) / (n * (n - 1)))
