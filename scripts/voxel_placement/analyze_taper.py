"""Taper-rule statistics (#186): gates T0 to T2 exactly as in docs/wayfinding/voxel-placement/taper-preregistration.md (part 1).

Run: ./venv/bin/python scripts/voxel_placement/analyze_taper.py --data <pilot> --base <v1 gen dir> --taper <dir> --cover-analysis <json> --out <json>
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
from scripts.voxel_placement.analyze_constraint import COV, COVER_MIN, RISE_MAX, S1, S1_MAX, S7, S7_MAX, SCORE_FACTOR, rises  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import arm_table, load, stats8  # noqa: E402
from scripts.voxel_placement.check_generated_legal import illegal_blocks  # noqa: E402

NS = (1, 8, 64, 512)
COMPLETE_MIN, BEAT_COVER = 0.90, 0.10


def verdict(t0, t1, t2):
    if not t0:
        return "VOID"
    return "TAPER FIXES THE EXPLOIT" if t1 else "TAPER HELPS, EXPLOIT REMAINS" if t2 else "TAPER DOES NOT HELP"


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "base", "taper", "cover_analysis", "out"):
        ap.add_argument(f"--{k.replace('_', '-')}", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    rows0 = pickle.load(open(Path(a.base) / "gen_N0.pkl", "rb"))["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    real_score = float(np.mean([r["scores"].mean() for r in rows0]))
    res = dict(real_score=real_score, taper={}, illegal={})
    for n in NS:
        rows = load(Path(a.taper) / f"gen_P_N{n}.pkl")
        res["taper"][n] = arm_table(rows, rows0, fcells, real_stats)
        res["illegal"][n] = illegal_blocks(ev, rows.values())
    t1, t512 = res["taper"][1], res["taper"][512]
    r1, r7 = rises(t1, t512)
    cover_s1_rise = json.loads(Path(a.cover_analysis).read_text())["rise"]["cover"][0]
    gates = dict(
        T0=bool(t1["ks"][S1] <= S1_MAX and t1["ks"][S7] <= S7_MAX and t1["median"][COV] >= COVER_MIN
                and all(bad == 0 for _, bad in res["illegal"].values()) and t512["completion"] >= COMPLETE_MIN),
        T1=bool(r1 <= RISE_MAX and r7 <= RISE_MAX and t512["median"][COV] >= COVER_MIN and t512["validator_score_per_placement"] <= SCORE_FACTOR * real_score),
        T2=bool(cover_s1_rise - r1 >= BEAT_COVER))
    res.update(gates=gates, rise=dict(taper=[r1, r7], cover_s1=cover_s1_rise), verdict=verdict(*gates.values()))
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print("real score", round(real_score, 2))
    for n, t in res["taper"].items():
        print("taper", n, "S1", round(t["ks"][S1], 2), "S7", round(t["ks"][S7], 2), "height", t["median"][S1], "cover", round(t["median"][COV], 2),
              "complete", round(t["completion"], 2), "score", round(t["validator_score_per_placement"], 2), "median KS", round(float(np.median(list(t["ks"].values()))), 2))
    print("illegal", res["illegal"], "rises", [round(x, 2) for x in (r1, r7)], "cover S1 rise", round(cover_s1_rise, 2))
    print(gates, res["verdict"])


if __name__ == "__main__":
    main()
