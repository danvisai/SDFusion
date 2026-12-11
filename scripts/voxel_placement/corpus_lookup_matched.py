"""Footprint-matched containment and volume-band check of the validator pilot (#186).

Amendment in docs/wayfinding/voxel-placement/corpus-lookup-preregistration.md (K=50 matched buildings by
footprint IoU; F1/F2 containment; V volume band [p5, p95] of the matched buildings; C combined).

Run: ./venv/bin/python scripts/voxel_placement/corpus_lookup_matched.py --data <dir> --scores <npy> --out <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement.corpus_lookup import G, SEED, corpus, pairs, state  # noqa: E402

K = 50


def fp16(fp):
    return fp.reshape(len(fp), G, 4, G, 4).any(axis=(2, 4))


def fp_variants(fp):
    """[N, 8, 256] footprints under the same 8 symmetries as corpus() applies to the 3D grids."""
    out = np.zeros((len(fp), 8, G * G), np.float32)
    for n, f in enumerate(fp):
        j = 0
        for flip in (False, True):
            h = f[::-1] if flip else f
            for k in range(4):
                out[n, j] = np.rot90(h, k, axes=(0, 1)).reshape(-1)
                j += 1
    return out


def matched_sets(ev_fp, train_fp, dev):
    """For each eval footprint, the variant indices (building * 8 + symmetry) of the K best IoU buildings."""
    T = torch.from_numpy(fp_variants(fp16(train_fp)).reshape(-1, G * G)).to(dev)
    E = torch.from_numpy(fp16(ev_fp).reshape(len(ev_fp), -1).astype(np.float32)).to(dev)
    out = np.zeros((len(ev_fp), K), np.int64)
    for s in range(0, len(E), 200):
        e = E[s:s + 200]
        inter = e @ T.T
        iou = (inter / (e.sum(1, keepdim=True) + T.sum(1)[None] - inter).clamp(min=1)).reshape(len(e), -1, 8)
        best, sym = iou.max(2)
        top = best.topk(K, dim=1).indices
        out[s:s + 200] = (top * 8 + torch.gather(sym, 1, top)).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    train, ev = dict(np.load(Path(a.data) / "train.npz")), dict(np.load(Path(a.data) / "eval.npz"))
    model = np.load(a.scores)
    pr = pairs(ev, np.random.default_rng(SEED))           # same 20,000 prefixes as the first check
    idx = np.array([i for p in pr for i in p])            # real, swap, real, swap, ...
    cache = {}
    states = np.stack([state(ev, i, cache).reshape(-1) for i in idx]).astype(np.float32)
    mat = corpus(train)
    sets = matched_sets(ev["fp"], train["fp"], dev)       # per eval building
    B = torch.from_numpy(mat).to(dev)
    vol = B.sum(1)
    l_f1, l_f2, v_score, v_acc = (np.zeros(len(idx)) for _ in range(4))
    s_f1 = np.zeros(len(idx))
    for s in range(0, len(idx), 200):
        sl = slice(s, s + 200)
        m = torch.from_numpy(sets[ev["b"][idx[sl]]]).to(dev)            # [c, K]
        S = torch.from_numpy(states[sl]).to(dev)
        size = S.sum(1, keepdim=True)
        ov = torch.einsum("cv,ckv->ck", S, B[m])
        l_f1[sl] = ((ov >= size - 0.5).float().mean(1)).cpu().numpy()
        l_f2[sl] = (ov / size).max(1).values.cpu().numpy()
        p95 = torch.quantile(vol[m], 0.95, dim=1)
        v_score[sl] = ((p95 - size[:, 0]) / p95).cpu().numpy()
        v_acc[sl] = (size[:, 0] <= p95).float().cpu().numpy()
    y = np.tile([1, 0], len(pr))
    scores = {"F1_fraction_containing": l_f1, "F2_max_coverage": l_f2, "V_score": v_score,
              "F1_times_Vaccept": l_f1 * v_acc, "model_armA": model[idx]}
    res = dict(n_prefixes=len(pr), K=K)
    for name, sc in scores.items():
        r, w = sc[0::2], sc[1::2]
        res[name] = dict(M1_auc=float(roc_auc_score(y, sc)), M2_paired_acc=float(((r > w) + 0.5 * (r == w)).mean()))
    res["spearman_model_vs"] = {n: float(spearmanr(model[idx], scores[n])[0]) for n in ("F1_fraction_containing", "F2_max_coverage", "V_score")}
    acc = {"V_accept": v_acc, "F1_gt0": (l_f1 > 0).astype(float), "C_accept": ((l_f1 > 0) * v_acc)}
    res["acceptance"] = {n: dict(real=float(x[0::2].mean()), swap=float(x[1::2].mean())) for n, x in acc.items()}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
