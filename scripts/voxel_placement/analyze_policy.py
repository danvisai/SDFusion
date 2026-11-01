"""Analysis of the policy step (#186), exactly the gates in docs/wayfinding/voxel-placement/policy-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_policy.py --data <dir> --base <gen dir> --mit <mit dir> --pol <pol dir> --policy <policy dir> --out <json>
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

REAL_SCORE_FACTOR, G1_RATIO, G2_DROP, G3_RISE = 2.0, 3.0, 0.20, 0.20


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "base", "mit", "pol", "policy", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    with open(Path(a.base) / "gen_N0.pkl", "rb") as f:
        rows0 = pickle.load(f)["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    real_score = float(np.mean([r["scores"].mean() for r in rows0]))
    res = dict(real_median=dict(zip(NAMES8, np.median(real_stats, 0).tolist())), real_score_per_placement=real_score, arms={})
    files = {"R0_N1": Path(a.mit) / "gen_R0_N1.pkl", "V_N512": Path(a.pol) / "gen_V_N512.pkl"}
    files.update({f"P_N{n}": Path(a.pol) / f"gen_P_N{n}.pkl" for n in (1, 8, 64, 512)})
    for name, p in files.items():
        if p.exists():
            res["arms"][name] = arm_table(load(p), rows0, fcells, real_stats)
    g1 = json.loads((Path(a.policy) / "result.json").read_text())
    res["G1"] = dict(top5=g1["top5"], random_top5=g1["baseline"]["random_top5"], ratio=g1["top5_ratio"], passed=g1["top5_ratio"] >= G1_RATIO)
    arms = res["arms"]
    if all(k in arms for k in ("R0_N1", "P_N1", "P_N512")):
        r0, p1, p512 = (arms[k]["ks"] for k in ("R0_N1", "P_N1", "P_N512"))
        med = lambda ks: float(np.median(list(ks.values())))
        res["G2"] = dict(S1_R0=r0["S1_max_height"], S1_P1=p1["S1_max_height"], S1_drop=r0["S1_max_height"] - p1["S1_max_height"],
                         median_ks_R0=med(r0), median_ks_P1=med(p1))
        res["G2"]["passed"] = bool(res["G2"]["S1_drop"] >= G2_DROP and res["G2"]["median_ks_P1"] < res["G2"]["median_ks_R0"])
        res["G3"] = dict(S1_rise=p512["S1_max_height"] - p1["S1_max_height"], S7_rise=p512["S7_ground_contact_share"] - p1["S7_ground_contact_share"],
                         score_per_placement=arms["P_N512"]["validator_score_per_placement"], score_limit=REAL_SCORE_FACTOR * real_score)
        res["G3"]["passed"] = bool(res["G3"]["S1_rise"] <= G3_RISE and res["G3"]["S7_rise"] <= G3_RISE
                                   and res["G3"]["score_per_placement"] <= res["G3"]["score_limit"])
        res["verdict"] = ("POLICY FAILS" if not res["G1"]["passed"] else "PROPOSALS NOT FIXED" if not res["G2"]["passed"]
                          else "REWARD EXPLOITED" if not res["G3"]["passed"] else "REWARD HOLDS ON THIS TEST")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("real_score_per_placement", "G1", "G2", "G3", "verdict") if k in res}, indent=1))
    for k, v in arms.items():
        print(k, "ks", {s[:2]: round(x, 2) for s, x in v["ks"].items()}, "score", round(v["validator_score_per_placement"], 2),
              "compl", round(v["completion"], 2), "blocks", round(v["mean_blocks"], 1))


if __name__ == "__main__":
    main()
