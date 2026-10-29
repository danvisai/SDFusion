"""Corpus-containment lookup check of the validator pilot (#186).

Is a state (placed prefix + candidate block) contained in a real train building, under the 8 vertical-axis
symmetries? Scores real vs swapped candidates with that lookup and compares with the pilot model.
Pre-registration: docs/wayfinding/voxel-placement/corpus-lookup-preregistration.md

Run: ./venv/bin/python scripts/voxel_placement/corpus_lookup.py --data <dir> --scores <npy> --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

CELL, G = 4, 16
N_PREFIXES, SEED = 20000, 2


def paint(pieces, grid=None):
    grid = np.zeros((G, G, G), bool) if grid is None else grid
    for x, y, z, s in pieces // CELL:
        grid[x:x + s, y:y + s, z:z + s] = True
    return grid


def symmetries(g):
    out = []
    for flip in (False, True):
        h = g[::-1] if flip else g
        out += [np.rot90(h, k, axes=(0, 2)) for k in range(4)]
    return out


def corpus(train):
    offs, pcs = train["offs"], train["pcs"]
    n = len(offs) - 1
    mat = np.zeros((n * 8, G ** 3), np.float32)
    for b in range(n):
        for j, s in enumerate(symmetries(paint(pcs[offs[b]:offs[b + 1]]))):
            mat[b * 8 + j] = s.reshape(-1)
    return mat


def pairs(ev, rng):
    order = np.argsort(ev["pid"], kind="stable")
    pid, label = ev["pid"][order], ev["label"][order]
    starts = np.r_[0, np.nonzero(np.diff(pid))[0] + 1]
    ends = np.r_[starts[1:], len(pid)]
    out = []
    for s, e in zip(starts, ends):
        lab = label[s:e]
        if (lab == 1).sum() == 1 and (lab == 0).any():
            out.append((order[s:e][lab == 1][0], order[s:e][lab == 0][0]))      # real, first swap (as M1/M2)
    pick = rng.choice(len(out), min(N_PREFIXES, len(out)), replace=False)
    return [out[i] for i in pick]


def state(ev, i, cache):
    b, k = int(ev["b"][i]), int(ev["k"][i])
    if (b, k) not in cache:
        start = int(ev["offs"][b])
        cache[(b, k)] = paint(ev["pcs"][start:start + k])
    return paint(ev["cand"][i][None], cache[(b, k)].copy())


def lookup(states, mat, dev):
    B = torch.from_numpy(mat).to(dev)
    l1, l2 = np.zeros(len(states)), np.zeros(len(states))
    torch.backends.cuda.matmul.allow_tf32 = True          # 0/1 inputs are exact, accumulation is fp32
    for s in range(0, len(states), 500):
        S = torch.from_numpy(states[s:s + 500]).to(dev)
        size = S.sum(1, keepdim=True)
        ov = S @ B.T
        l1[s:s + 500] = (ov / size).max(1).values.cpu().numpy()
        l2[s:s + 500] = torch.log1p((ov >= size - 0.5).sum(1).float()).cpu().numpy()
    return l1, l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    train, ev = dict(np.load(Path(a.data) / "train.npz")), dict(np.load(Path(a.data) / "eval.npz"))
    model = np.load(a.scores)
    rng = np.random.default_rng(SEED)
    pr = pairs(ev, rng)
    cache = {}
    idx = np.array([i for p in pr for i in p])                 # real, swap, real, swap, ...
    states = np.stack([state(ev, i, cache).reshape(-1) for i in idx]).astype(np.float32)
    mat = corpus(train)
    print("states", states.shape, "corpus", mat.shape, flush=True)
    l1, l2 = lookup(states, mat, "cuda")
    res = dict(n_prefixes=len(pr), corpus_buildings=len(mat) // 8)
    y = np.tile([1, 0], len(pr))
    for name, sc in (("L1_max_coverage", l1), ("L2_log_full_containments", l2), ("model_armA", model[idx])):
        r, w = sc[0::2], sc[1::2]
        res[name] = dict(M1_auc=float(roc_auc_score(y, sc)),
                         M2_paired_acc=float(((r > w) + 0.5 * (r == w)).mean()))
    res["spearman_model_vs"] = {n: float(spearmanr(model[idx], s)[0]) for n, s in (("L1", l1), ("L2", l2))}
    res["share_full_containment"] = dict(real=float((l1[0::2] >= 1 - 1e-6).mean()), swap=float((l1[1::2] >= 1 - 1e-6).mean()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
