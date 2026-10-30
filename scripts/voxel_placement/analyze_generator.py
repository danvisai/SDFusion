"""Analysis of the generator test (#186), exactly the measures in
docs/wayfinding/voxel-placement/generator-test-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_generator.py --data <dir> --gen <dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402

NAMES = ["S1_max_height", "S2_footprint_coverage", "S3_components", "S4_exposed_faces_per_cell",
         "S5_share_in_blocks_ge16", "S6_height_variance", "S7_ground_contact_share"]
ARMS = [1, 8, 64, 512]


def occupancy(blocks):
    occ = np.zeros((L.GC,) * 3, bool)
    for x, y, z, s in blocks.astype(int) // 4:
        occ[x:x + s, y:y + s, z:z + s] = True
    return occ


def stats(blocks, fcells):
    occ = occupancy(blocks)
    vol = occ.sum()
    cols = occ.any(axis=1)
    height = np.where(occ.any(axis=(0, 2)))[0].max() + 1
    colh = np.where(cols, (occ * (np.arange(L.GC)[None, :, None] + 1)).max(axis=1), 0)
    padded = np.pad(occ, 1)
    faces = sum(int((occ & ~np.roll(padded, sh, axis)[1:-1, 1:-1, 1:-1]).sum()) for axis in range(3) for sh in (1, -1))
    sizes = blocks[:, 3].astype(int) // 4
    return [float(height), cols.sum() / max(1, fcells.sum()), float(ndimage.label(occ)[1]), faces / vol,
            float((sizes ** 3)[sizes >= 4].sum() / (sizes ** 3).sum()), float(colh[cols].var()),
            float(occ[:, 0, :].sum() / vol)]


def audit(real, gen, groups, seed=0):
    X = np.vstack([real, gen])
    y = np.r_[np.zeros(len(real)), np.ones(len(gen))]
    g = np.r_[groups, groups]
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def real_vs_real(real, seed):
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.r_[np.zeros(len(real) // 2), np.ones(len(real) - len(real) // 2)])
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(real, y):
        oof[te] = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(real[tr], y[tr]).predict_proba(real[te])[:, 1]
    return float(roc_auc_score(y, oof))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    gens = {n: pickle.load(open(Path(a.gen) / f"gen_N{n}.pkl", "rb")) for n in ARMS if (Path(a.gen) / f"gen_N{n}.pkl").exists()}
    real_run = pickle.load(open(Path(a.gen) / "gen_N0.pkl", "rb"))
    rows0 = real_run["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    groups = np.arange(len(rows0))
    real_stats = np.array([stats(r["real"], f) for r, f in zip(rows0, fcells)])
    res = dict(n_buildings=len(rows0), real_median=dict(zip(NAMES, np.median(real_stats, 0).tolist())),
               real_placement_mean_score=float(np.mean([r["scores"].mean() for r in rows0])),
               control_real_vs_real_auc=real_vs_real(real_stats, 0),
               control_real_vs_real_auc_mean20=float(np.mean([real_vs_real(real_stats, s) for s in range(20)])),
               arms={})
    for n, d in gens.items():
        rows = {r["building"]: r for r in d["rows"]}
        idx = [i for i, r in enumerate(rows0) if r["building"] in rows]
        gs = np.array([stats(rows[rows0[i]["building"]]["blocks"], fcells[i]) for i in idx])
        rs = real_stats[idx]
        arm = dict(n_buildings=len(idx), completion=float(np.mean([rows[rows0[i]["building"]]["complete"] for i in idx])),
                   mean_blocks=float(np.mean([len(rows[rows0[i]["building"]]["blocks"]) for i in idx])),
                   mean_step_score=float(np.mean([rows[rows0[i]["building"]]["scores"].mean() for i in idx])),
                   median=dict(zip(NAMES, np.median(gs, 0).tolist())),
                   ks={nm: float(ks_2samp(gs[:, k], rs[:, k]).statistic) for k, nm in enumerate(NAMES)})
        if len(idx) >= 20:
            arm["audit_auc"] = audit(rs, gs, groups[idx])
        res["arms"][str(n)] = arm
    a1, a512 = res["arms"].get("1"), res["arms"].get("512")
    if a1 and a512:
        k1, k5 = a1["ks"], a512["ks"]
        res["readings"] = dict(
            median_ks_N1=float(np.median(list(k1.values()))), median_ks_N512=float(np.median(list(k5.values()))),
            stats_improved_512_vs_1=int(sum(k5[s] < k1[s] for s in NAMES)),
            toward_real=bool(np.median(list(k5.values())) < np.median(list(k1.values())) and sum(k5[s] < k1[s] for s in NAMES) >= 5),
            exploit_signature=[s for s in NAMES if k5[s] >= 0.5 and k5[s] - k1[s] >= 0.15],
            reward_inflation_512_minus_real=a512["mean_step_score"] - res["real_placement_mean_score"],
            harness_N1_completion_ok=a1["completion"] >= 0.90,
            harness_real_vs_real_ok=0.40 <= res["control_real_vs_real_auc"] <= 0.60)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
