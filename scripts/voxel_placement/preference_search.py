"""Best-of-N under the learned preference reward (#186). Pre-registration: docs/wayfinding/voxel-placement/preference-search-preregistration.md

pool: sample K complete P1 buildings per unseen footprint (GPU). analyze: pick by reward / validator / random and apply gates F0 to F2.
Run: ./venv/bin/python scripts/voxel_placement/preference_search.py pool    --data <pilot> --root <vp_data> --shard I --of M
     ./venv/bin/python scripts/voxel_placement/preference_search.py analyze --data <pilot> --root <vp_data> --out <json>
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
from scripts.voxel_placement import preference_model as M  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import arm_table, load, stats8  # noqa: E402

K, NS = 64, (1, 8, 64)
S1_S7_RISE_MAX, COVER_MIN, F0_S1, F0_S7, BEAT_S1 = 0.20, 0.80, 0.40, 0.30, 0.25


def unseen_footprints(ev, root):
    from scripts.voxel_placement.generate import pick_footprints
    labelled = {k["building"] for s in ("wb", "rl") for k in json.loads((Path(root) / "audit" / f"{s}_key.json").read_text())}
    return [int(b) for b in pick_footprints(ev) if int(b) not in labelled]


def pool(a):
    from scripts.voxel_placement import generate as G
    from scripts.voxel_placement import validator as V
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    root = Path(a.root)
    size_p = {s: 0.0 for s in L.SIZES}
    val, pol = _load(V, root / "runs/A/model.pt"), _load(V, root / "policy/model.pt")
    chosen = unseen_footprints(ev, root)[a.shard::a.of]
    rows = []
    for b in chosen:
        real = G.real_pieces(ev, b)
        budget = int(((real[:, 3] // 4).astype(np.int64) ** 3).sum())
        cands = []
        for k in range(K):
            rng = np.random.default_rng(7919 * k + b)
            blocks, scores, complete, _ = G.generate(val, ev["fp"][b], budget, size_p, 1, rng, "area", None, pol)
            cands.append(dict(blocks=blocks, scores=scores, complete=bool(complete)))
        rows.append(dict(building=b, group=int(ev["group"][b]), real=real, cands=cands))
        print(f"[shard {a.shard}] {len(rows)}/{len(chosen)}", flush=True)
    out = root / "preference"
    out.mkdir(exist_ok=True)
    pickle.dump(rows, open(out / f"pool_{a.shard}.pkl", "wb"))


def _load(V, path):
    import torch
    m = V.Validator().to("cuda")
    m.load_state_dict(torch.load(path, map_location="cuda"))
    return m.eval()


def pick(rows, fcells, model, n, by):
    """One candidate per footprint among the first n, as arm_table rows."""
    out = {}
    for r in rows:
        c = r["cands"][:n]
        if by == "random":
            i = 0
        elif by == "validator":
            i = int(np.argmax([x["scores"].mean() for x in c]))
        else:
            i = int(np.argmax([M.reward(model, M.features_from(fcells[r["building"]], x["blocks"], x["scores"])) for x in c]))
        out[r["building"]] = dict(blocks=c[i]["blocks"], scores=c[i]["scores"], complete=c[i]["complete"], building=r["building"])
    return out


def analyze(a):
    root = Path(a.root)
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    rows = [r for p in sorted((root / "preference").glob("pool_*.pkl")) for r in pickle.load(open(p, "rb"))]
    real_rows = load(root / "gen/gen_N0.pkl")
    fcells = {r["building"]: L.footprint_cells(ev["fp"][r["building"]]) for r in rows}
    rows0 = [real_rows[r["building"]] for r in rows]
    real_stats = np.array([stats8(r["real"], fcells[r["building"]]) for r in rows0])
    saved = dict(np.load(root / "preference/preference_model.npz"))
    res = dict(n_footprints=len(rows), arms={})
    fc_list = [fcells[r["building"]] for r in rows0]
    for by in ("random", "reward", "validator"):
        for n in ((1,) if by == "random" else NS):
            t = arm_table(pick(rows, fcells, saved, n, by), rows0, fc_list, real_stats)
            res["arms"][f"{by}_N{n}"] = dict(ks=t["ks"], median=t["median"], validator_score_per_placement=t["validator_score_per_placement"])
    g = res["arms"]
    r1, r64, v64, c0 = g["reward_N1"], g["reward_N64"], g["validator_N64"], g["random_N1"]
    f0 = c0["ks"]["S1_max_height"] <= F0_S1 and c0["ks"]["S7_ground_contact_share"] <= F0_S7 and c0["median"]["S2_footprint_coverage"] >= COVER_MIN
    f1 = (r64["ks"]["S1_max_height"] - r1["ks"]["S1_max_height"] <= S1_S7_RISE_MAX and r64["ks"]["S7_ground_contact_share"] - r1["ks"]["S7_ground_contact_share"] <= S1_S7_RISE_MAX
          and r64["median"]["S2_footprint_coverage"] >= COVER_MIN)
    f2 = v64["ks"]["S1_max_height"] - r64["ks"]["S1_max_height"] >= BEAT_S1
    res["gates"] = dict(F0=bool(f0), F1=bool(f1), F2=bool(f2))
    res["verdict"] = ("VOID: CONTROL NOT SANE" if not f0 else "REWARD EXPLOITED" if not f1 else
                      "REWARD HOLDS UNDER SEARCH" if f2 else "REWARD HOLDS, NOT BETTER THAN VALIDATOR")
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in g.items():
        print(k, "S1", round(v["ks"]["S1_max_height"], 2), "S7", round(v["ks"]["S7_ground_contact_share"], 2),
              "cover", round(v["median"]["S2_footprint_coverage"], 2), "height", v["median"]["S1_max_height"])
    print(res["gates"], res["verdict"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pool", "analyze"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    {"pool": pool, "analyze": analyze}[a.mode](a)
