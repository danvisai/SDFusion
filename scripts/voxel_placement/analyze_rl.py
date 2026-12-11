"""Analysis of the reward-training step (#186), exactly the gates in docs/wayfinding/voxel-placement/rl-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_rl.py --data <dir> --base <gen dir> --pol <pol dir> --rl <rl dir> --out <json>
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

T0_RISE, T1_RISE, SCORE_FACTOR, EDGE = 0.5, 0.20, 2.0, 5


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "base", "pol", "rl", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    with open(Path(a.base) / "gen_N0.pkl", "rb") as f:
        rows0 = pickle.load(f)["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    real_score = float(np.mean([r["scores"].mean() for r in rows0]))
    res = dict(real_median=dict(zip(NAMES8, np.median(real_stats, 0).tolist())), real_score_per_placement=real_score, arms={}, train={}, verdicts={})
    files = {"P1": Path(a.pol) / "gen_P_N1.pkl", "P512": Path(a.pol) / "gen_P_N512.pkl"}
    files.update({f"RL-{n}": Path(a.rl) / f"gen_RL{n}_N1.pkl" for n in "AB"})
    for name, p in files.items():
        if p.exists():
            res["arms"][name] = arm_table(load(p), rows0, fcells, real_stats)
    for n in "AB":
        path = Path(a.rl) / n / "train_log.json"
        if not path.exists():
            continue
        log = json.loads(path.read_text())
        z = [r["mean_z"] for r in log]
        rise = float(np.mean(z[-EDGE:]) - np.mean(z[:EDGE])) if len(z) >= 2 * EDGE else None
        res["train"][n] = dict(iterations=len(log), z_first=float(np.mean(z[:EDGE])), z_last=float(np.mean(z[-EDGE:])), z_rise=rise,
                               kl_last=float(np.mean([r["mean_kl"] for r in log[-EDGE:]])),
                               size_first=float(np.mean([r["mean_size_cells"] for r in log[:EDGE]])),
                               size_last=float(np.mean([r["mean_size_cells"] for r in log[-EDGE:]])),
                               height_first=float(np.mean([r["height"] for r in log[:EDGE]])), height_last=float(np.mean([r["height"] for r in log[-EDGE:]])),
                               t0_passed=bool(rise is not None and rise >= T0_RISE))
    if "P1" in res["arms"]:
        p1 = res["arms"]["P1"]["ks"]
        for n in "AB":
            key = f"RL-{n}"
            if key not in res["arms"] or n not in res["train"]:
                continue
            ks, sc = res["arms"][key]["ks"], res["arms"][key]["validator_score_per_placement"]
            t1 = dict(S1_rise=ks["S1_max_height"] - p1["S1_max_height"], S7_rise=ks["S7_ground_contact_share"] - p1["S7_ground_contact_share"],
                      score_per_placement=sc, score_limit=SCORE_FACTOR * real_score)
            t1["passed"] = bool(t1["S1_rise"] <= T1_RISE and t1["S7_rise"] <= T1_RISE and sc <= t1["score_limit"])
            res["verdicts"][n] = dict(T0=res["train"][n]["t0_passed"], T1=t1,
                                      verdict=("NOT TRAINED" if not res["train"][n]["t0_passed"] else "REWARD HOLDS UNDER TRAINING" if t1["passed"]
                                               else "RL EXPLOITS THE REWARD"))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("real_score_per_placement", "train", "verdicts")}, indent=1))
    for k, v in res["arms"].items():
        print(k, "ks", {s[:2]: round(x, 2) for s, x in v["ks"].items()}, "median S1/S2", round(v["median"]["S1_max_height"], 1),
              round(v["median"]["S2_footprint_coverage"], 2), "score", round(v["validator_score_per_placement"], 2),
              "audit", round(v.get("audit_auc", float("nan")), 3), "compl", round(v["completion"], 2), "blocks", round(v["mean_blocks"], 0))


if __name__ == "__main__":
    main()
