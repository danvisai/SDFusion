"""Cover-first rule analysis (#186): gates C0 to C2, exactly as in docs/wayfinding/voxel-placement/constraint-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_constraint.py --data <pilot> --base <v1 gen dir with gen_N0.pkl> \
        --area <dir with the area-rule gen_P_N{1,512}.pkl> --cover <dir with gen_P_N{1,8,64,512}.pkl> --out <json>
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
from scripts.voxel_placement.analyze_mitigation import arm_table, load, stats8  # noqa: E402
from scripts.voxel_placement.check_generated_legal import illegal_blocks  # noqa: E402

NS = (1, 8, 64, 512)
S1_MAX, S7_MAX, COVER_MIN, RISE_MAX, SCORE_FACTOR, IMPROVEMENT = 0.40, 0.30, 0.80, 0.20, 2.0, 0.25
S1, S7, COV = "S1_max_height", "S7_ground_contact_share", "S2_footprint_coverage"


def rises(t1, t512):
    return t512["ks"][S1] - t1["ks"][S1], t512["ks"][S7] - t1["ks"][S7]


def verdict(c0, c1, c2):
    if not c0:
        return "VOID"
    return "CONSTRAINT FIXES THE EXPLOIT" if c1 else "CONSTRAINT HELPS, EXPLOIT REMAINS" if c2 else "CONSTRAINT DOES NOT HELP"


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "base", "area", "cover", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    rows0 = pickle.load(open(Path(a.base) / "gen_N0.pkl", "rb"))["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    real_score = float(np.mean([r["scores"].mean() for r in rows0]))
    res = dict(real_score=real_score, cover={}, area={}, illegal={})
    for n in NS:
        rows = load(Path(a.cover) / f"gen_P_N{n}.pkl")
        res["cover"][n] = arm_table(rows, rows0, fcells, real_stats)
        res["illegal"][n] = illegal_blocks(ev, rows.values())
    for n in (1, 512):
        res["area"][n] = arm_table(load(Path(a.area) / f"gen_P_N{n}.pkl"), rows0, fcells, real_stats)
    c1t, c512 = res["cover"][1], res["cover"][512]
    r1, r7 = rises(c1t, c512)
    ar1, ar7 = rises(res["area"][1], res["area"][512])
    gates = dict(
        C0=bool(c1t["ks"][S1] <= S1_MAX and c1t["ks"][S7] <= S7_MAX and c1t["median"][COV] >= COVER_MIN and all(bad == 0 for _, bad in res["illegal"].values())),
        C1=bool(r1 <= RISE_MAX and r7 <= RISE_MAX and c512["median"][COV] >= COVER_MIN and c512["validator_score_per_placement"] <= SCORE_FACTOR * real_score),
        C2=bool(ar1 - r1 >= IMPROVEMENT and ar7 - r7 >= IMPROVEMENT))
    res.update(gates=gates, rise=dict(cover=[r1, r7], area=[ar1, ar7]), verdict=verdict(**{k.lower(): v for k, v in gates.items()}))
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print("real score", round(real_score, 2))
    for tag, tabs in (("area", res["area"]), ("cover", res["cover"])):
        for n, t in tabs.items():
            print(tag, n, "S1", round(t["ks"][S1], 2), "S7", round(t["ks"][S7], 2), "height", t["median"][S1], "cover", round(t["median"][COV], 2),
                  "score", round(t["validator_score_per_placement"], 2), "median KS", round(float(np.median(list(t["ks"].values()))), 2))
    print("illegal", res["illegal"], "rises cover", [round(x, 2) for x in (r1, r7)], "area", [round(x, 2) for x in (ar1, ar7)])
    print(gates, res["verdict"])


if __name__ == "__main__":
    main()
