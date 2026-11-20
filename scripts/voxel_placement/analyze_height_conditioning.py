"""Height-conditioning gates (#186). Exactly docs/wayfinding/voxel-placement/height-conditioning-preregistration.md.

Scores PH-pred (and the PH-real ceiling) against the P1 control on the 192 buildings, 4 draws each, per-building means.
Run: ./venv_tournament/bin/python scripts/voxel_placement/analyze_height_conditioning.py --data <pilot> --diag <policy_diag> --out <json>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import height_regressor as HR  # noqa: E402
from scripts.voxel_placement import policy_diagnosis as PD  # noqa: E402
from scripts.voxel_placement.analyze_tournament import extrude_grid, paired, real_pieces  # noqa: E402

C1_MIN, C2_MIN, ALPHA, BOOT, DRAWS = 0.5, 0.05, 0.05, 10000, 4


def column_error(blocks, h_real, mask):
    """Mean over the footprint-and-occupied columns of |generated column count - real column count|, in cells."""
    h = C.grid_of(blocks).reshape(16, 16, 16).sum(1)
    return float((np.abs(h - h_real) * mask).sum() / mask.sum())


def per_building(roll, pop, ev, hr, mask):
    """{metric: [192] per-building mean over the draws} plus the draws' own-IoU grids' diversity."""
    rows = {}
    for r in roll["rows"]:
        rows.setdefault(r["building"], {})[r["draw"]] = r
    assert sorted(rows) == sorted(pop), "population differs"
    assert all(sorted(d) == list(range(DRAWS)) for d in rows.values()), f"expected {DRAWS} draws per building"
    out = {k: [] for k in ("E", "iou", "complete", "diversity", "coverage", "precision")}
    for b in pop:
        real = C.grid_of(real_pieces(ev, b))
        i = pop.index(b)
        draws = [rows[b][d] for d in range(DRAWS)]
        grids = [C.grid_of(d["blocks"]) for d in draws]
        out["E"].append(np.mean([column_error(d["blocks"], hr[b], mask[b]) for d in draws]))
        out["iou"].append(np.mean([PD.own_iou(g, real) for g in grids]))
        out["complete"].append(np.mean([d["complete"] for d in draws]))
        out["diversity"].append(C.pairwise_diversity(np.stack(grids)))
        cr = real.reshape(16, 16, 16).any(1)
        cov = [(g.reshape(16, 16, 16).any(1) & cr).sum() / max(1, cr.sum()) for g in grids]
        prec = [(g.reshape(16, 16, 16).any(1) & cr).sum() / max(1, g.reshape(16, 16, 16).any(1).sum()) for g in grids]
        out["coverage"].append(np.mean(cov))
        out["precision"].append(np.mean(prec))
    return {k: np.array(v) for k, v in out.items()}


def boot(d, rng):
    i = rng.integers(0, len(d), (BOOT, len(d)))
    m = d[i].mean(1)
    return float(d.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def gates(arm, p1, rng):
    mean_gap, ci = boot(p1["E"] - arm["E"], rng)
    med, p = paired(arm["iou"], p1["iou"])
    return dict(C1=dict(mean_E_reduction=mean_gap, ci=ci, holds=bool(mean_gap >= C1_MIN and ci[0] > 0)),
                C2=dict(median_iou_gain=med, wilcoxon_p=p, holds=bool(med >= C2_MIN and p < ALPHA)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--diag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    pop = PD.population(ev)
    hr, _ = HR.column_heights(ev["pcs"], ev["offs"])
    fc = ev["fp"].reshape(len(ev["fp"]), 16, 4, 16, 4).all((2, 4))
    mask = fc & (hr > 0)
    rolls = {n: pickle.load(open(Path(a.diag) / f"roll_{f}.pkl", "rb")) for n, f in
             (("P1", "P1_T1_x4"), ("PH_pred", "PH_pred"), ("PH_real", "PH_real"))}
    res = {n: per_building(r, pop, ev, hr, mask) for n, r in rolls.items()}
    box = np.array([PD.own_iou(extrude_grid(ev["fp"][b], PD.G_budget(real_pieces(ev, b))), C.grid_of(real_pieces(ev, b))) for b in pop])
    rng = np.random.default_rng(0)
    g = {n: gates(res[n], res["P1"], rng) for n in ("PH_pred", "PH_real")}
    if g["PH_pred"]["C1"]["holds"] and g["PH_pred"]["C2"]["holds"]:
        verdict = "CONDITIONING FIXES HEIGHTS"
    elif g["PH_pred"]["C1"]["holds"]:
        verdict = "HEIGHTS FIXED, SHAPE NOT"
    elif g["PH_real"]["C1"]["holds"]:
        verdict = "PROFILE QUALITY LIMITS IT"
    else:
        verdict = "POLICY IGNORES THE CHANNEL"
    desc = {}
    for n, r in res.items():
        med, p = paired(r["iou"], box)
        desc[n] = dict(mean_E=float(r["E"].mean()), median_iou=float(np.median(r["iou"])), mean_iou=float(r["iou"].mean()), gap_to_box=med, wilcoxon_p_vs_box=p,
                       beats_box=bool(med >= 0.02 and p < ALPHA), share_closer_than_box=float((r["iou"] > box + 1e-9).mean()), complete_share=float(r["complete"].mean()),
                       diversity=float(r["diversity"].mean()), coverage=float(np.median(r["coverage"])), precision=float(np.median(r["precision"])))
    out = dict(n=len(pop), verdict=verdict, gates=g, descriptive=desc, box_median_iou=float(np.median(box)))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
