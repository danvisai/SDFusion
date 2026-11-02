"""Scale-up analysis (#186): gates D0 to D2 and the verdict, exactly as in
docs/wayfinding/voxel-placement/scale-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_scale.py --data <pilot dir> --base <v1 gen dir> --scale <vp_data/scale> \
        --v2-validator <runs_v2/A> --v2-policy <policy_v2> --v1-analysis <policy/analysis.json> --out <json>
Expects <scale>/gen_N0.pkl (real placements scored by V2) and <scale>/gen_P2_N{1,8,64,512}.pkl.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import NAMES8, arm_table, load, stats8  # noqa: E402

AUC_MIN, TOP5_RATIO_MIN, RISE_MAX, SCORE_FACTOR, IMPROVEMENT = 0.80, 3.0, 0.20, 2.0, 0.25


def verdict(d0, d1, d2):
    if not d0:
        return "SCALE-UP BROKEN"
    if d1:
        return "SCALE FIXES THE EXPLOIT"
    return "SCALE HELPS BUT DOES NOT FIX IT" if d2 else "SCALE DOES NOT HELP"


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "base", "scale", "v2-validator", "v2-policy", "v1-analysis", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    with open(Path(a.base) / "gen_N0.pkl", "rb") as f:
        rows0 = pickle.load(f)["rows"]                       # building order and real pieces (identical for v1 and v2)
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    scale = Path(a.scale)
    with open(scale / "gen_N0.pkl", "rb") as f:
        real_score = float(np.mean([r["scores"].mean() for r in pickle.load(f)["rows"]]))   # real placements under V2
    res = dict(real_median=dict(zip(NAMES8, np.median(real_stats, 0).tolist())), real_score_per_placement_v2=real_score, arms={})
    for n in (1, 8, 64, 512):
        p = scale / f"gen_P2_N{n}.pkl"
        if p.exists():
            res["arms"][f"P2_N{n}"] = arm_table(load(p), rows0, fcells, real_stats)
    val = json.loads((Path(getattr(a, "v2_validator")) / "result.json").read_text())["eval"]
    pol = json.loads((Path(getattr(a, "v2_policy")) / "result.json").read_text())
    v1 = json.loads(Path(a.v1_analysis).read_text())
    res["D0"] = dict(M1_auc=val["M1_auc"], M2_paired_acc=val["M2_paired_acc"], top5_ratio=pol["top5_ratio"], top5=pol["top5"])
    res["D0"]["passed"] = bool(val["M1_auc"] >= AUC_MIN and pol["top5_ratio"] >= TOP5_RATIO_MIN)
    arms = res["arms"]
    if "P2_N1" in arms and "P2_N512" in arms:
        k1, k512 = arms["P2_N1"]["ks"], arms["P2_N512"]["ks"]
        s1, s7 = k512["S1_max_height"] - k1["S1_max_height"], k512["S7_ground_contact_share"] - k1["S7_ground_contact_share"]
        score = arms["P2_N512"]["validator_score_per_placement"]
        res["D1"] = dict(S1_rise=s1, S7_rise=s7, score_per_placement=score, score_limit=SCORE_FACTOR * real_score,
                         passed=bool(s1 <= RISE_MAX and s7 <= RISE_MAX and score <= SCORE_FACTOR * real_score))
        res["D2"] = dict(S1_rise_v1=v1["G3"]["S1_rise"], S7_rise_v1=v1["G3"]["S7_rise"],
                         S1_improvement=v1["G3"]["S1_rise"] - s1, S7_improvement=v1["G3"]["S7_rise"] - s7)
        res["D2"]["passed"] = bool(res["D2"]["S1_improvement"] >= IMPROVEMENT and res["D2"]["S7_improvement"] >= IMPROVEMENT)
        res["verdict"] = verdict(res["D0"]["passed"], res["D1"]["passed"], res["D2"]["passed"])
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("real_score_per_placement_v2", "D0", "D1", "D2", "verdict") if k in res}, indent=1))
    for k, v in arms.items():
        print(k, "ks", {s[:2]: round(x, 2) for s, x in v["ks"].items()}, "score", round(v["validator_score_per_placement"], 2),
              "compl", round(v["completion"], 2), "blocks", round(v["mean_blocks"], 1), "audit_auc", round(v.get("audit_auc", float("nan")), 3))


if __name__ == "__main__":
    main()
