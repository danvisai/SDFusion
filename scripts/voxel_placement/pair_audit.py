"""Blind pair audit of whole buildings (#186). Pre-registration: docs/wayfinding/voxel-placement/taper-preregistration.md

One question per card: which of two buildings on the same footprint looks more like a real building (A, B, can't tell).
build: write the HTML and the key. score: apply gates I0 and A1 to the answers.

Run: ./venv/bin/python scripts/voxel_placement/pair_audit.py build --data <pilot> --root <vp_data> --out <dir>
     ./venv/bin/python scripts/voxel_placement/pair_audit.py score --out <dir> --answers <json>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import preference_model as M  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import load  # noqa: E402
from scripts.voxel_placement.human_audit import fill_page  # noqa: E402
from scripts.voxel_placement.render_constraint import bbox_for  # noqa: E402
from scripts.voxel_placement.whole_building_audit import building_png  # noqa: E402

N_FOOTPRINTS, SEED, ORDER_SEED = 15, 11, 1
COMPARISONS = {"I": ("real", "area512"), "P1": ("taper512", "cover512"), "P2": ("taper512", "real"),
               "P3": ("cover512", "real"), "P4": ("reward64", "validator64"), "P5": ("reward64", "real")}
I0_MIN_DECIDED, I0_REAL_SHARE, A1_MIN_DECIDED, ALPHA = 10, 0.80, 8, 0.05
INTRO = """Each card shows one footprint (tan on the ground) built two ways with the same amount of building volume.
Pick the one that looks more like a real building, or say you can't tell. No scores or labels are shown.
Answers are saved in this browser as you go."""


def binom_p_ge(k, n):
    """P(X >= k) for X ~ Binomial(n, 0.5)."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def arms_for(ev, root, b, pools, model):
    c = pools[b]["cands"]
    fc = L.footprint_cells(ev["fp"][b])
    rw = [M.reward(model, M.features_from(fc, x["blocks"], x["scores"])) for x in c]
    return int(np.argmax(rw)), int(np.argmax([x["scores"].mean() for x in c])), c


def build(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    root = Path(a.root)
    real = load(root / "gen/gen_N0.pkl")
    gens = {"area512": load(root / "pol/gen_P_N512.pkl"), "cover512": load(root / "cover/gen_P_N512.pkl"), "taper512": load(root / "taper/gen_P_N512.pkl")}
    pools = {r["building"]: r for p in sorted((root / "preference").glob("pool_*.pkl")) for r in pickle.load(open(p, "rb"))}
    model = dict(np.load(root / "preference/preference_model.npz"))
    audited = {k["building"] for s in ("wb", "rl") for k in json.loads((root / "audit" / f"{s}_key.json").read_text())}
    eligible = sorted(b for b in pools if b not in audited and all(b in g for g in gens.values()) and len(real[b]["real"]) >= 5)
    chosen = [eligible[i] for i in np.random.default_rng(SEED).choice(len(eligible), N_FOOTPRINTS, replace=False)]
    rng = np.random.default_rng(ORDER_SEED)
    arms = {}
    for b in chosen:
        ir, iv, cands = arms_for(ev, root, b, pools, model)
        arms[b] = {"real": real[b]["real"], **{k: g[b]["blocks"] for k, g in gens.items()},
                   "reward64": cands[ir]["blocks"], "validator64": cands[iv]["blocks"]}
    plan = []                                           # every card of every footprint, shuffled together so one footprint is not shown in a run
    for b in chosen:
        for cid, (x, y) in COMPARISONS.items():
            plan.append((b, cid, (x, y) if rng.random() < 0.5 else (y, x)))
    plan = [plan[i] for i in rng.permutation(len(plan))]
    cards, key = [], []
    for ci, (b, cid, sides) in enumerate(plan):
        key.append(dict(card=ci, building=int(b), comparison=cid, A=sides[0], B=sides[1]))
        bb = bbox_for(L.footprint_cells(ev["fp"][b]), list(arms[b].values()))
        imgs = "".join(f'<h2>Building {s}</h2><img src="data:image/png;base64,{building_png(ev, b, arms[b][arm], bb)}" alt="building {s}">'
                       for s, arm in zip("AB", sides))
        cards.append(f'<div class="card"><h2 style="font-size:18px">Pair {ci + 1} of {len(plan)}</h2>{imgs}'
                     f'<h2>Which looks more like a real building?</h2><div class="btns" data-case="p{ci}">'
                     '<button data-v="A">A</button><button data-v="B">B</button><button data-v="none">Can\'t tell</button></div></div>')
        print(f"card {ci + 1}/{len(plan)}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs_v2_audit.html").write_text(fill_page("".join(cards), len(key), "Building pairs", INTRO, "pairs_v2"))
    (out / "pairs_v2_key.json").write_text(json.dumps(key, indent=1))
    print("wrote", out / "pairs_v2_audit.html", len(key), "cards")


def tally(key, ans):
    """{comparison: dict(first=wins of the first arm, second=wins of the second, none=can't tell)} in COMPARISONS order."""
    out = {c: dict(first=0, second=0, none=0) for c in COMPARISONS}
    for k in key:
        v = ans.get(f"p{k['card']}")
        if v not in ("A", "B"):
            out[k["comparison"]]["none"] += v == "none"
            continue
        winner = k[v]
        out[k["comparison"]]["first" if winner == COMPARISONS[k["comparison"]][0] else "second"] += 1
    return out


def verdict(t):
    i, p1 = t["I"], t["P1"]
    decided_i = i["first"] + i["second"]
    res = dict(I0=bool(decided_i >= I0_MIN_DECIDED and i["first"] / decided_i >= I0_REAL_SHARE))
    n1 = p1["first"] + p1["second"]
    if not res["I0"]:
        return res, "NON-DISCRIMINATING"
    if n1 < A1_MIN_DECIDED:
        return res, "INCONCLUSIVE"
    if binom_p_ge(p1["first"], n1) < ALPHA:
        return res, "TAPER PREFERRED"
    if binom_p_ge(p1["second"], n1) < ALPHA:
        return res, "COVER PREFERRED"
    return res, "NO DETECTABLE DIFFERENCE"


def score(a):
    out = Path(a.out)
    key = json.loads((out / "pairs_v2_key.json").read_text())
    ans = json.loads(Path(a.answers).read_text())
    t = tally(key, ans)
    gates, v = verdict(t)
    desc = {}
    for c, (x, y) in COMPARISONS.items():
        n = t[c]["first"] + t[c]["second"]
        desc[c] = dict(first=x, second=y, **t[c], decided=n, first_share=t[c]["first"] / n if n else None,
                       p_first_wins=binom_p_ge(t[c]["first"], n) if n else None)
    res = dict(n_answered=sum(1 for k in key if f"p{k['card']}" in ans), n_cards=len(key), gates=gates, verdict=v, comparisons=desc)
    (out / "pairs_v2_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "score"])
    for k in ("data", "root", "answers"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": build, "score": score}[a.mode](a)
