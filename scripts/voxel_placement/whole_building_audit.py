"""Whole-building human audit (#186/#192). Pre-registration:
docs/wayfinding/voxel-placement/whole-building-audit-preregistration.md

build: write the answer page (4 unlabelled buildings per footprint) and a private key.
score: read the owner's answers and compute the pre-registered readings.

Run: ./venv/bin/python scripts/voxel_placement/whole_building_audit.py build --data <dir> --base <gen dir> --mit <mit dir> --pol <pol dir> --out <dir>
     ./venv/bin/python scripts/voxel_placement/whole_building_audit.py score --out <dir> --answers <json>
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.human_audit import PAGE, fill_page  # noqa: E402
from scripts.voxel_placement.render_generated import draw  # noqa: E402

N_FOOTPRINTS, MIN_REAL_BLOCKS = 20, 10
LETTERS = "ABCDE"
# suite -> arms, generated-arm pickles (relative to the dirs given on the command line), footprint seed, file prefix,
# the arm(s) under test, and the reference arm they are compared to (preregistrations: whole-building-audit, rl-audit)
SUITES = {
    "wb": dict(arms=("real", "P1", "P512", "R0"), src={"P1": ("pol", "gen_P_N1.pkl"), "P512": ("pol", "gen_P_N512.pkl"), "R0": ("mit", "gen_R0_N1.pkl")},
               seed=0, prefix="wb", test=("P512",), ref="P1", version="wb_audit_v1", title="Building audit, whole buildings",
               verdicts=("HUMANS DISAGREE WITH THE VALIDATOR", "HUMANS ACCEPT SEARCHED BUILDINGS"), auc_arms=("P1", "P512"), what="four"),
    "rl": dict(arms=("real", "P1", "RLA", "RLB", "R0"),
               src={"P1": ("pol", "gen_P_N1.pkl"), "RLA": ("rl", "gen_RLA_N1.pkl"), "RLB": ("rl", "gen_RLB_N1.pkl"), "R0": ("mit", "gen_R0_N1.pkl")},
               seed=2, prefix="rl", test=("RLA", "RLB"), ref="P1", version="rl_audit_v1", title="Building audit, trained policies",
               verdicts=("HUMANS REJECT RL BUILDINGS", "HUMANS ACCEPT RL BUILDINGS"), auc_arms=("P1", "RLA", "RLB"), what="five"),
}
INSTRUMENT_REAL, INSTRUMENT_GAP, DISAGREE_DROP, ACCEPT_DROP = 0.70, 0.30, 0.20, 0.10
INTRO = """Each card shows one footprint (tan on the ground) built {what} different ways, with the same amount of building
volume. Judge each building on its own: could it be a real building? Then pick the one that looks best, or say you
can't pick. No scores or counts are shown. Answers are saved in this browser as you go."""


def load(path):
    with open(path, "rb") as f:
        return {r["building"]: r for r in pickle.load(f)["rows"]}


def building_png(ev, b, blocks, bbox):
    fcells = L.footprint_cells(ev["fp"][b])
    fig = plt.figure(figsize=(9, 4.2), dpi=80)
    for c, azim in enumerate((235, 145)):
        ax = fig.add_subplot(1, 2, c + 1, projection="3d")
        draw(ax, fcells, blocks, bbox)
        ax.view_init(elev=24, azim=azim)
    fig.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def build(a):
    su = SUITES[a.suite]
    ARMS = su["arms"]
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    real = load(Path(a.base) / "gen_N0.pkl")
    gens = {k: load(Path(getattr(a, d)) / f) for k, (d, f) in su["src"].items()}
    eligible = sorted(b for b, r in real.items() if len(r["real"]) >= MIN_REAL_BLOCKS and all(b in g for g in gens.values()))
    rng = np.random.default_rng(su["seed"])
    chosen = [eligible[i] for i in rng.choice(len(eligible), N_FOOTPRINTS, replace=False)]
    order_rng = np.random.default_rng(1)
    cards, key = [], []
    for ci, b in enumerate(chosen):
        blocks = {"real": real[b]["real"], **{k: g[b]["blocks"] for k, g in gens.items()}}
        scores = {"real": float(real[b]["scores"].mean()), **{k: float(g[b]["scores"].mean()) for k, g in gens.items()}}
        fcells = L.footprint_cells(ev["fp"][b])
        xs, zs = np.nonzero(fcells)
        top = max(int(((v[:, 1] + v[:, 3]) // 4).max()) for v in blocks.values() if len(v)) + 1
        bbox = (np.array([xs.min(), zs.min()]), np.array([xs.max() + 1, zs.max() + 1, top]))
        arms = [ARMS[i] for i in order_rng.permutation(len(ARMS))]
        key.append(dict(card=ci, building=int(b), group=int(real[b]["group"]), slots={LETTERS[i]: arm for i, arm in enumerate(arms)},
                        validator_score={LETTERS[i]: scores[arm] for i, arm in enumerate(arms)}))
        rows = ""
        for i, arm in enumerate(arms):
            png = building_png(ev, b, blocks[arm], bbox)
            rows += (f'<h2>Building {LETTERS[i]}</h2><img src="data:image/png;base64,{png}" alt="building {LETTERS[i]}">'
                     f'<div class="btns" data-case="c{ci}_{LETTERS[i]}"><button data-v="yes">Could be real</button>'
                     f'<button data-v="no">Not real</button><button data-v="unsure">Unsure</button></div>')
        rows += ('<h2>Which looks best?</h2><div class="btns" data-case="best%d">' % ci
                 + "".join(f'<button data-v="{x}">{x}</button>' for x in LETTERS) + '<button data-v="none">Can\'t pick</button></div>')
        cards.append(f'<div class="card"><h2 style="font-size:18px">Footprint {ci + 1} of {N_FOOTPRINTS}</h2>{rows}</div>')
        print(f"card {ci + 1}/{N_FOOTPRINTS}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pre = su["prefix"]
    (out / f"{pre}_audit.html").write_text(fill_page("".join(cards), N_FOOTPRINTS * (len(ARMS) + 1), su["title"], INTRO.format(what=su["what"]), su["version"]))
    (out / f"{pre}_key.json").write_text(json.dumps(key, indent=1))
    print("wrote", out / f"{pre}_audit.html")


def boot(values_by_card, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    cards = list(values_by_card)
    stats = [fn([values_by_card[c] for c in rng.choice(len(cards), len(cards))]) for _ in range(n)]
    return [float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))]


def score(a):
    su = SUITES[a.suite]
    ARMS, pre = su["arms"], su["prefix"]
    out = Path(a.out)
    key = json.loads((out / f"{pre}_key.json").read_text())
    ans = json.loads(Path(a.answers).read_text())
    per_card = []                                       # per card: {arm: (answer, score)}, best arm
    for k in key:
        ci = k["card"]
        per_card.append(dict(
            ratings={k["slots"][s]: (ans.get(f"c{ci}_{s}"), k["validator_score"][s]) for s in LETTERS},
            best=(k["slots"].get(ans.get(f"best{ci}")) if ans.get(f"best{ci}") in LETTERS else None),
            top_scored=max(LETTERS, key=lambda s: k["validator_score"][s]), slots=k["slots"],
            best_slot=ans.get(f"best{ci}")))

    def yes_share(cards, arm):
        r = [c["ratings"][arm][0] for c in cards if c["ratings"][arm][0] in ("yes", "no")]
        return float(np.mean([x == "yes" for x in r])) if r else float("nan")

    res = dict(n_cards=len(per_card), A={}, A_ci={}, unsure_share={}, best_share={})
    for arm in ARMS:
        res["A"][arm] = yes_share(per_card, arm)
        res["A_ci"][arm] = boot(dict(enumerate(per_card)), lambda cs, arm=arm: yes_share(cs, arm))
        res["unsure_share"][arm] = float(np.mean([c["ratings"][arm][0] == "unsure" for c in per_card]))
    picked = [c["best"] for c in per_card if c["best"]]
    res["best_share"] = {arm: (float(np.mean([p == arm for p in picked])) if picked else float("nan")) for arm in ARMS}
    res["best_picked_cards"] = len(picked)
    both = [c for c in per_card if c["best_slot"] in LETTERS]
    res["best_is_top_validator_score"] = float(np.mean([c["best_slot"] == c["top_scored"] for c in both])) if both else float("nan")
    rated = [(c["ratings"][arm][0], c["ratings"][arm][1]) for c in per_card for arm in su["auc_arms"] if c["ratings"][arm][0] in ("yes", "no")]
    labels = np.array([x == "yes" for x, _ in rated])
    res["validator_auc_for_yes"] = float(roc_auc_score(labels, [s for _, s in rated])) if 0 < labels.sum() < len(labels) else None
    A = res["A"]
    ok = A["real"] >= INSTRUMENT_REAL and A["R0"] <= A["real"] - INSTRUMENT_GAP
    res["instrument_check"] = dict(passed=bool(ok), A_real=A["real"], A_R0=A["R0"])
    if not ok:
        res["verdict"] = "NON-DISCRIMINATING (nothing else read)"
    else:
        pooled = [c["ratings"][arm][0] for c in per_card for arm in su["test"] if c["ratings"][arm][0] in ("yes", "no")]
        a_test = float(np.mean([x == "yes" for x in pooled])) if pooled else float("nan")
        res["A_test_pooled"] = a_test
        bad, good = su["verdicts"]
        res["verdict"] = bad if a_test <= A[su["ref"]] - DISAGREE_DROP else good if a_test >= A[su["ref"]] - ACCEPT_DROP else "INCONCLUSIVE"
    (out / f"{pre}_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "score"])
    ap.add_argument("--suite", choices=list(SUITES), default="wb")
    for k in ("data", "base", "mit", "pol", "rl", "answers"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": build, "score": score}[args.mode](args)
