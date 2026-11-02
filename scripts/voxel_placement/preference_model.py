"""Pairwise preference reward model (#186). Pre-registration: docs/wayfinding/voxel-placement/preference-preregistration.md

A Bradley-Terry model over whole-building features, fit to the owner's best-of-N picks from the two whole-building audits
(wb, rl): the picked building beats every other building on its card. Features are the eight shape statistics S1 to S8
and the frozen validator's score per placement. Evaluated by footprint-grouped cross-validation.

Run: ./venv/bin/python scripts/voxel_placement/preference_model.py --data <pilot dir> --root <vp_data> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import NAMES8, load, stats8  # noqa: E402

SOURCES = {"wb": dict(P1=("pol", "gen_P_N1.pkl"), P512=("pol", "gen_P_N512.pkl"), R0=("mit", "gen_R0_N1.pkl")),
           "rl": dict(P1=("pol", "gen_P_N1.pkl"), RLA=("rl", "gen_RLA_N1.pkl"), RLB=("rl", "gen_RLB_N1.pkl"), R0=("mit", "gen_R0_N1.pkl"))}
FEATURES = NAMES8 + ["validator_score"]
FOLDS, C_REG, SEED = 10, 1.0, 0
ACC_LOWER_MIN, BEAT_VALIDATOR_MIN = 0.5, 0.10


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def features_from(fcells, blocks, scores):
    return np.array(stats8(blocks, fcells) + [float(np.mean(scores))])


def features(ev, b, blocks, scores):
    return features_from(L.footprint_cells(ev["fp"][b]), blocks, scores)


def collect(ev, root):
    """Cards from both audits: [(suite, footprint, {arm: feature vector}, best arm or None)]."""
    root, audit = Path(root), Path(root) / "audit"
    real = load(root / "gen/gen_N0.pkl")
    cards = []
    for suite, srcs in SOURCES.items():
        gens = {arm: load(root / d / f) for arm, (d, f) in srcs.items()}
        key = json.loads((audit / f"{suite}_key.json").read_text())
        ans = json.loads((audit / f"{suite}_answers.json").read_text())
        for k in key:
            b = k["building"]
            feats = {"real": features(ev, b, real[b]["real"], real[b]["scores"])}
            feats.update({arm: features(ev, b, g[b]["blocks"], g[b]["scores"]) for arm, g in gens.items()})
            pick = ans.get(f"best{k['card']}")
            cards.append((suite, b, feats, k["slots"].get(pick) if pick in k["slots"] else None))
    return cards


def pairs_of(cards):
    """(winner features, loser features, footprint id) for every picked card against each other arm."""
    return [(f[best], f[arm], (s, b)) for s, b, f, best in cards if best for arm in f if arm != best]


def fit_bt(pairs, c=C_REG):
    """Bradley-Terry on feature differences: P(w beats l) = sigmoid(theta . (x_w - x_l)). Standardised, L2, no intercept."""
    x = np.array([w for w, _, _ in pairs] + [l for _, l, _ in pairs])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    d = np.array([(w - l) / sd for w, l, _ in pairs])
    X = np.concatenate([d, -d])
    y = np.r_[np.ones(len(d)), np.zeros(len(d))]
    m = LogisticRegression(C=c, fit_intercept=False).fit(X, y)
    return dict(theta=m.coef_[0], sd=sd, mu=mu)


def reward(model, x):
    return (np.asarray(x) / model["sd"]) @ model["theta"]


def accuracy(model, pairs):
    return float(np.mean([reward(model, w) > reward(model, l) for w, l, _ in pairs])) if pairs else float("nan")


def cross_validate(pairs, folds=FOLDS, seed=SEED):
    """Footprint-grouped CV: all pairs of a footprint are held out together. Returns per-pair correctness for the learned
    reward, for the validator score alone, and for 'prefer the lower height'."""
    groups = sorted({g for _, _, g in pairs})
    rng = np.random.default_rng(seed)
    fold_of = {g: i % folds for i, g in enumerate(rng.permutation(len(groups)))}
    fold_of = {groups[g]: f for g, f in fold_of.items()}
    learned, validator, shorter = [], [], []
    for f in range(folds):
        tr = [p for p in pairs if fold_of[p[2]] != f]
        te = [p for p in pairs if fold_of[p[2]] == f]
        if not te or not tr:
            continue
        m = fit_bt(tr)
        for w, l, _ in te:
            learned.append(bool(reward(m, w) > reward(m, l)))
            validator.append(bool(w[-1] > l[-1]))
            shorter.append(bool(w[0] < l[0]))
    return dict(learned=learned, validator=validator, shorter=shorter)


def summarise(flags):
    k, n = int(sum(flags)), len(flags)
    lo, hi = wilson(k, n)
    return dict(correct=k, n=n, accuracy=k / n if n else None, ci95=[lo, hi])


def verdict(cv):
    e0 = summarise(cv["learned"])
    e1 = e0["accuracy"] - summarise(cv["validator"])["accuracy"]
    gates = dict(E0=e0["ci95"][0] > ACC_LOWER_MIN, E1=e1 >= BEAT_VALIDATOR_MIN)
    if not gates["E0"]:
        return gates, "PREFERENCES NOT LEARNABLE FROM THESE LABELS"
    return gates, "PREFERENCE MODEL LEARNS" if gates["E1"] else "NO BETTER THAN THE VALIDATOR"


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "root", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    cards = collect(ev, a.root)
    pairs = pairs_of(cards)
    cv = cross_validate(pairs)
    gates, v = verdict(cv)
    model = fit_bt(pairs)
    arms = sorted({arm for _, _, f, _ in cards for arm in f})
    mean_reward = {arm: float(np.mean([reward(model, f[arm]) for _, _, f, _ in cards if arm in f])) for arm in arms}
    res = dict(n_cards=len(cards), n_picked=sum(1 for c in cards if c[3]), n_pairs=len(pairs),
               n_footprints=len({g for _, _, g in pairs}),
               cv={k: summarise(x) for k, x in cv.items()}, gates=gates, verdict=v,
               theta=dict(zip(FEATURES, model["theta"].tolist())), in_sample_accuracy=accuracy(model, pairs),
               mean_reward_by_arm_in_sample=mean_reward)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "preference_result.json").write_text(json.dumps(res, indent=1))
    np.savez(Path(a.out) / "preference_model.npz", **model)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
