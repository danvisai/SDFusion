"""Pre-registered no-learned-context baselines (B0, B1) for the validator pilot (#186).

B0: gradient-boosted trees on the candidate's own features. B1: B0 plus cheap prefix context. The reference
baseline is whichever scores the higher eval M1. Fit on train examples (subsampled for speed), scored on eval.

Run: ./venv/bin/python scripts/voxel_placement/baselines.py --data <dir> --out <result.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import geometry as G  # noqa: E402
from scripts.voxel_placement.metrics import pilot_metrics  # noqa: E402


def features(z, max_examples=0, seed=0):
    """Rows of (B0 features, B1 extra features), labels, pids, building ids for an .npz of examples."""
    fp, pcs, offs = z["fp"], z["pcs"], z["offs"]
    b, k, cand, label, pid = z["b"], z["k"], z["cand"].astype(np.int64), z["label"], z["pid"]
    idx = np.arange(len(b))
    if max_examples and len(idx) > max_examples:
        keep = set(np.unique(pid)[np.random.default_rng(seed).permutation(len(np.unique(pid)))[:max_examples // 2]])
        idx = np.array([i for i in idx if pid[i] in keep])
    b0, b1 = [], []
    cache_key, occ = None, None
    for i in idx:                                    # examples are stored building-major, k ascending
        bi, ki = int(b[i]), int(k[i])
        n = offs[bi + 1] - offs[bi]
        f = fp[bi]
        xs, zs = np.nonzero(f.any(axis=1))[0], np.nonzero(f.any(axis=0))[0]
        w, d = xs.max() + 1, zs.max() + 1
        x, y, zz, s = cand[i]
        b0.append([s, x / w, y, zz / d, w, d, ki / n])
        if cache_key is None or cache_key[0] != bi or cache_key[1] > ki:
            occ, cache_key, painted = np.zeros((G.N,) * 3, bool), (bi, 0), 0
        for p in pcs[offs[bi] + painted:offs[bi] + ki]:
            px, py, pz, ps = map(int, p)
            occ[px:px + ps, py:py + ps, pz:pz + ps] = True
        painted, cache_key = ki, (bi, ki)
        top = (np.nonzero(occ.any(axis=(0, 2)))[0].max() + 1) if ki else 0
        touch = 0
        for sl in (occ[x - 1, y:y + s, zz:zz + s] if x > 0 else [], occ[x + s, y:y + s, zz:zz + s] if x + s < G.N else [],
                   occ[x:x + s, y:y + s, zz - 1] if zz > 0 else [], occ[x:x + s, y:y + s, zz + s] if zz + s < G.N else [],
                   occ[x:x + s, y - 1, zz:zz + s] if y > 0 else []):
            touch += int(np.sum(sl))
        b1.append([ki, top, occ.any(axis=1).sum() / max(1, f.sum()), touch / (5 * s * s)])
    b0, b1 = np.array(b0, np.float32), np.array(b1, np.float32)
    return b0, np.hstack([b0, b1]), label[idx], pid[idx], b[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=300_000)
    a = ap.parse_args()
    tr = np.load(Path(a.data) / "train.npz")
    ev = np.load(Path(a.data) / "eval.npz")
    tr0, tr1, ytr, _, _ = features(tr, a.max_train)
    ev0, ev1, yev, pid_ev, _ = features(ev)
    res = {}
    for name, xtr, xev in (("B0", tr0, ev0), ("B1", tr1, ev1)):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(xtr, ytr)
        res[name] = pilot_metrics(pid_ev, yev, clf.predict_proba(xev)[:, 1])
        print(name, {k: res[name][k] for k in ("M1_auc", "M2_paired_acc", "M3_top1_of_8")}, flush=True)
    res["reference"] = max(("B0", "B1"), key=lambda n: res[n]["M1_auc"])
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
