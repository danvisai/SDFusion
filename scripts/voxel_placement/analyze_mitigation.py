"""Analysis of the reward-mitigation test (#186), exactly the readings in
docs/wayfinding/voxel-placement/reward-mitigation-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_mitigation.py --data <dir> --base <gen dir> --mit <mit dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_generator import NAMES, audit, occupancy, stats  # noqa: E402

NAMES8 = NAMES + ["S8_unsupported_below_share"]
TRAINED_ON = {"B": {"S2_footprint_coverage", "S7_ground_contact_share"}, "C": {"S2_footprint_coverage", "S7_ground_contact_share"}}
REF_N1 = {"A1": ("base", 1), "A3": ("base", 1), "B": ("R0", 1), "C": ("R0", 1)}


def stats8(blocks, fcells):
    occ = occupancy(blocks)
    below_empty = np.zeros_like(occ)
    below_empty[:, 1:, :] = ~occ[:, :-1, :]
    s8 = float((occ & below_empty).sum() / occ.sum())          # cells at y > 0 with an empty cell directly below
    return stats(blocks, fcells) + [s8]


def load(path):
    return {r["building"]: r for r in pickle.load(open(path, "rb"))["rows"]}


def arm_table(rows, rows0, fcells, real_stats):
    idx = [i for i, r in enumerate(rows0) if r["building"] in rows]
    gs = np.array([stats8(rows[rows0[i]["building"]]["blocks"], fcells[i]) for i in idx])
    rs = real_stats[idx]
    ks = {nm: float(ks_2samp(gs[:, k], rs[:, k]).statistic) for k, nm in enumerate(NAMES8)}
    sel = [rows[rows0[i]["building"]] for i in idx]
    out = dict(n=len(idx), ks=ks, median=dict(zip(NAMES8, np.median(gs, 0).tolist())),
               completion=float(np.mean([r["complete"] for r in sel])), mean_blocks=float(np.mean([len(r["blocks"]) for r in sel])),
               validator_score_per_placement=float(np.mean([r["scores"].mean() for r in sel])))
    if "components" in sel[0]:
        comp = np.concatenate([r["components"] for r in sel])
        out.update(mean_z=float(comp[:, 0].mean()), mean_pen=float(comp[:, 1].mean()), mean_dG=float(comp[:, 2].mean()),
                   share_differs_from_validator_choice=float(comp[:, 3].mean()))
    if len(idx) >= 20:
        out["audit_auc"] = audit(rs[:, :7], gs[:, :7], np.array(idx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--mit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    rows0 = pickle.load(open(Path(a.base) / "gen_N0.pkl", "rb"))["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    res = dict(real_median=dict(zip(NAMES8, np.median(real_stats, 0).tolist())), arms={})
    for n in (1, 8, 64, 512):                                  # baseline validator-only arms, S1 to S8 on the same rule
        res["arms"][f"base_N{n}"] = arm_table(load(Path(a.base) / f"gen_N{n}.pkl"), rows0, fcells, real_stats)
    for name in ("R0", "A1", "A3", "B", "C"):
        for n in (1, 64, 512):
            p = Path(a.mit) / f"gen_{name}_N{n}.pkl"
            if p.exists():
                res["arms"][f"{name}_N{n}"] = arm_table(load(p), rows0, fcells, real_stats)
    base512 = res["arms"]["base_N512"]["ks"]
    s8_exploited = base512["S8_unsupported_below_share"] >= 0.5
    res["baseline_N512_S8_ks"] = base512["S8_unsupported_below_share"]
    res["S8_counted_as_exploited"] = bool(s8_exploited)
    verdicts = {}
    for name in ("A1", "A3", "B", "C"):
        key = f"{name}_N512"
        if key not in res["arms"]:
            continue
        ks = res["arms"][key]["ks"]
        ref_name, ref_n = REF_N1[name]
        ref_ks = res["arms"][f"base_N{ref_n}" if ref_name == "base" else f"R0_N1"]["ks"] if (ref_name == "base" or "R0_N1" in res["arms"]) else None
        held = [s for s in NAMES8 if s not in TRAINED_ON.get(name, set())]
        exploited = ["S1_max_height"] + (["S7_ground_contact_share"] if name in ("A1", "A3") else []) + \
                    (["S8_unsupported_below_share"] if s8_exploited else [])
        sig = [s for s in held if ref_ks and ks[s] >= 0.5 and ks[s] - ref_ks[s] >= 0.15]
        drops = {s: base512[s] - ks[s] for s in exploited}
        a_ok, b_ok = not sig, all(d >= 0.25 for d in drops.values())
        c_ok = res["arms"][key].get("mean_z", -1) > 0
        partial = any(d >= 0.15 for d in drops.values())
        verdicts[name] = dict(exploit_signature_stats=sig, exploited_stats=exploited,
                              drop_vs_baseline_N512={s: round(d, 3) for s, d in drops.items()},
                              a_no_signature=a_ok, b_drops_ge_0_25=b_ok, c_mean_z_above_0=c_ok,
                              verdict="MITIGATED" if (a_ok and b_ok and c_ok) else "PARTIAL" if partial else "NO EFFECT OR WORSE")
    res["verdicts"] = verdicts
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(real_median=res["real_median"], baseline_N512_S8_ks=res["baseline_N512_S8_ks"], verdicts=verdicts), indent=1))
    for k, v in res["arms"].items():
        print(k, "ks", {s[:2]: round(x, 2) for s, x in v["ks"].items()}, "score", round(v["validator_score_per_placement"], 2),
              "compl", round(v["completion"], 2), {m: round(v[m], 2) for m in ("mean_z", "mean_pen", "mean_dG", "share_differs_from_validator_choice") if m in v})


if __name__ == "__main__":
    main()
