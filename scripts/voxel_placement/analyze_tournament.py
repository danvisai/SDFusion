"""Tournament step (#186): Part 0 (instrument check) and the metric selection of Amendment 1.

Gates exactly as in docs/wayfinding/voxel-placement/tournament-preregistration.md including Amendment 1 / 1a.

  select : choose the distance (iou, s, p, h) on 300 eval footprints disjoint from the generator-test ones, real vs extruded box only.
  part0  : D0, D1, D2 on the 300 generator-test footprints with the selected distance, using the existing generations (no training).
  nonprism: Amendment 2, T-NP on the non-prism buildings (candidates vs the box), findability AUC and headroom descriptives.
  extrude: the original post-hoc box check under IoU (kept for provenance).

Run: ./venv_tournament/bin/python scripts/voxel_placement/analyze_tournament.py select|part0|extrude --data <pilot dir> --pol <pol dir> --rl <rl dir> --out <json> [--selection <json>]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402

D0_GAP, D1_GAP, D2_GAP, ALPHA, TIE, BOOT = 0.10, 0.05, 0.05, 0.05, 0.005, 10000
SEL_SEED, PER_GROUP = 7, 25


def boot_ci(x, rng):
    """95% bootstrap CI of the median over footprints."""
    m = np.median(x[rng.integers(0, len(x), (BOOT, len(x)))], axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_gap_ci(a, b, rng):
    """95% bootstrap CI of median(a) - median(b), resampling footprints jointly (paired)."""
    i = rng.integers(0, len(a), (BOOT, len(a)))
    d = np.median(a[i], axis=1) - np.median(b[i], axis=1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def paired(real, other):
    """Median of the paired difference real - other, and the one-sided Wilcoxon p (real above other)."""
    d = real - other
    p = 1.0 if np.all(d == 0) else float(wilcoxon(d, alternative="greater").pvalue)
    return float(np.median(d)), p


def extrude_grid(fp, budget):
    """Trivial building: the footprint's full cells extruded to the height that spends the volume budget."""
    fc = L.footprint_cells(fp)
    g = np.zeros((C.G, C.G, C.G), bool)
    if fc.sum():
        for y in range(max(1, min(C.G, int(round(budget / fc.sum()))))):
            g[:, y, :] = fc
    return g.reshape(-1)


def budget_of(real):
    return int(((np.asarray(real)[:, 3] // 4).astype(np.int64) ** 3).sum())


def generator_test_footprints(ev):
    """The 300 footprints of the generator test (generate.pick_footprints, seed 0), reproduced without importing the validator."""
    rng = np.random.default_rng(0)
    has_pieces = np.diff(ev["offs"]) > 0
    out = []
    for g in np.unique(ev["group"]):
        out += list(rng.choice(np.nonzero((ev["group"] == g) & has_pieces)[0], 25, replace=False))
    return np.array(sorted(out))


def selection_footprints(ev):
    """Amendment 1 B: 25 per group (seed 7) among buildings with pieces that are NOT generator-test footprints."""
    rng = np.random.default_rng(SEL_SEED)
    has_pieces = np.diff(ev["offs"]) > 0
    used = set(int(b) for b in generator_test_footprints(ev))
    out = []
    for g in np.unique(ev["group"]):
        pool = [b for b in np.nonzero((ev["group"] == g) & has_pieces)[0] if int(b) not in used]
        out += list(rng.choice(pool, min(PER_GROUP, len(pool)), replace=False))
    return np.array(sorted(out))


def real_pieces(ev, b):
    return ev["pcs"][int(ev["offs"][b]):int(ev["offs"][b + 1])]


def select(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(dict(np.load(Path(a.data) / "train.npz")))
    chosen = selection_footprints(ev)
    assert not set(int(b) for b in chosen) & set(int(b) for b in generator_test_footprints(ev))
    R = {m: dict(real=[], box=[]) for m in C.METRICS}
    for b in chosen:
        fp, real = ev["fp"][int(b)], real_pieces(ev, int(b))
        idx, sym = corpus.targets(fp)
        tgt = corpus.target_grids(idx, sym)
        g_real, g_box = C.grid_of(real), extrude_grid(fp, budget_of(real))
        for m in C.METRICS:
            R[m]["real"].append(float(corpus.closeness(g_real[None], tgt, m)[0][0]))
            R[m]["box"].append(float(corpus.closeness(g_box[None], tgt, m)[0][0]))
    out = dict(n_footprints=len(chosen), seed=SEL_SEED, candidates={})
    for m in C.METRICS:
        real, box = np.array(R[m]["real"]), np.array(R[m]["box"])
        med_gap, p = paired(real, box)
        out["candidates"][m] = dict(median_real=float(np.median(real)), median_box=float(np.median(box)), median_gap=med_gap, wilcoxon_p=p,
                                    qualifies=bool(med_gap >= D2_GAP and p < ALPHA))
    qual = {m: c["median_gap"] for m, c in out["candidates"].items() if c["qualifies"]}
    if not qual:
        out.update(chosen=None, verdict="COARSE GRID EXHAUSTED")
    else:
        best = max(qual.values())
        out.update(chosen=next(m for m in C.METRICS if m in qual and qual[m] >= best - TIE), verdict="SELECTED")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for m, c in out["candidates"].items():
        print(f"{m:3s} real {c['median_real']:.3f} box {c['median_box']:.3f} gap {c['median_gap']:+.3f} p {c['wilcoxon_p']:.4f} qualifies {c['qualifies']}")
    print("chosen:", out["chosen"], "|", out["verdict"])


def part0_verdict(med, d2_ok):
    d0 = {k: med["real"] - med[k] for k in ("P512", "RL-A")}
    d0_ok = all(v >= D0_GAP for v in d0.values())
    d1 = med["real"] - med["P1"]
    d1_ok = d1 >= D1_GAP
    verdict = ("INSTRUMENT VOID" if not d0_ok else "COARSE GRID EXHAUSTED" if not d2_ok else "NO HEADROOM" if not d1_ok else "INSTRUMENT OK, TRAIN")
    return dict(D0_gaps=d0, D0_passed=d0_ok, D1_gap=d1, D1_passed=d1_ok, D2_passed=d2_ok, verdict=verdict)


def part0(a):
    sel = json.loads(Path(a.selection).read_text())
    if sel["chosen"] is None:
        print("selection found no qualifying distance: COARSE GRID EXHAUSTED, Part 0 not run")
        return
    metric = sel["chosen"]
    train = dict(np.load(Path(a.data) / "train.npz"))
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(train)
    files = {"P1": Path(a.pol) / "gen_P_N1.pkl", "P512": Path(a.pol) / "gen_P_N512.pkl",
             "RL-A": Path(a.rl) / "gen_RLA_N1.pkl", "RL-B": Path(a.rl) / "gen_RLB_N1.pkl"}
    rows = {k: pickle.load(open(p, "rb"))["rows"] for k, p in files.items()}
    ref = rows["P1"]
    for k, r in rows.items():
        assert [x["building"] for x in r] == [x["building"] for x in ref], f"{k}: footprints differ from P1's"
    assert [x["building"] for x in ref] == [int(b) for b in generator_test_footprints(ev)], "generations are not on the generator-test footprints"
    names = ["real", "box", *files]
    R = {k: [] for k in names}
    for n, row in enumerate(ref):
        fp = ev["fp"][int(row["building"])]
        idx, sym = corpus.targets(fp)
        tgt = corpus.target_grids(idx, sym)
        for k in names:
            g = C.grid_of(row["real"]) if k == "real" else extrude_grid(fp, row["budget"]) if k == "box" else C.grid_of(rows[k][n]["blocks"])
            R[k].append(float(corpus.closeness(g[None], tgt, metric)[0][0]))
    R = {k: np.array(v) for k, v in R.items()}
    rng = np.random.default_rng(0)
    med = {k: float(np.median(v)) for k, v in R.items()}
    d2_gap, d2_p = paired(R["real"], R["box"])
    out = dict(metric=metric, n_footprints=len(ref), K=C.K, par=med["real"], arms={}, paired_gap_to_real={},
               D2=dict(median_gap=d2_gap, wilcoxon_p=d2_p, passed=bool(d2_gap >= D2_GAP and d2_p < ALPHA)))
    for k, v in R.items():
        out["arms"][k] = dict(median=med[k], ci95=boot_ci(v, rng), mean=float(v.mean()))
        if k != "real":
            out["paired_gap_to_real"][k] = dict(median_gap=med["real"] - med[k], ci95=boot_gap_ci(R["real"], v, rng))
    out["part0"] = part0_verdict(med, out["D2"]["passed"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    np.savez(Path(a.out).with_suffix(".npz"), **{k.replace("-", ""): v for k, v in R.items()}, building=np.array([r["building"] for r in ref]))
    print("metric:", metric)
    for k in names:
        o = out["arms"][k]
        print(f"{k:5s} median R {o['median']:.3f}  ci95 [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}]  mean {o['mean']:.3f}")
    print(json.dumps(dict(D2=out["D2"], part0=out["part0"]), indent=1))


def candidate_table(real, box, ok):
    """Per candidate: paired median gap and Wilcoxon p over the footprints where ok is True; plus the qualifying winner by the Amendment 1 rule."""
    cands = {}
    for m in C.METRICS:
        gap, p = paired(real[m][ok], box[m][ok])
        cands[m] = dict(median_real=float(np.median(real[m][ok])), median_box=float(np.median(box[m][ok])), median_gap=gap, wilcoxon_p=p,
                        share_real_closer=float((real[m][ok] > box[m][ok] + 1e-9).mean()), share_box_closer=float((box[m][ok] > real[m][ok] + 1e-9).mean()),
                        qualifies=bool(gap >= D2_GAP and p < ALPHA))
    qual = {m: c["median_gap"] for m, c in cands.items() if c["qualifies"]}
    chosen = next(m for m in C.METRICS if m in qual and qual[m] >= max(qual.values()) - TIE) if qual else None
    return cands, chosen


def input_features(ev, b, budget):
    """What the agent knows about a footprint: cell count, perimeter, bounding-box fill, budget, group (one-hot added by the caller)."""
    fc = L.footprint_cells(ev["fp"][int(b)]).astype(int)
    pad = np.pad(fc, 1)
    perim = int((np.abs(np.diff(pad, axis=0)).sum() + np.abs(np.diff(pad, axis=1)).sum()))
    xs, zs = np.nonzero(fc)
    fill = float(fc.sum() / max(1, (np.ptp(xs) + 1) * (np.ptp(zs) + 1))) if len(xs) else 0.0
    return [float(fc.sum()), perim, fill, float(budget)]


def nonprism(a):
    """Amendment 2: T-NP. Candidates vs the box on the non-prism real buildings of every eval footprint outside the generator test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(dict(np.load(Path(a.data) / "train.npz")))
    test300 = [int(b) for b in generator_test_footprints(ev)]
    pop = [int(b) for b in np.nonzero(np.diff(ev["offs"]) > 0)[0] if int(b) not in set(test300)]
    assert not set(pop) & set(test300)

    def evaluate(buildings):
        R = {m: dict(real=[], box=[]) for m in C.METRICS}
        meta = []
        for b in buildings:
            fp, real = ev["fp"][b], real_pieces(ev, b)
            gr, gb = C.grid_of(real), extrude_grid(fp, budget_of(real))
            idx, sym = corpus.targets(fp)
            tgt = corpus.target_grids(idx, sym)
            for m in C.METRICS:
                R[m]["real"].append(float(corpus.closeness(gr[None], tgt, m)[0][0]))
                R[m]["box"].append(float(corpus.closeness(gb[None], tgt, m)[0][0]))
            meta.append((C.is_prism(gr), float((gr & gb).sum() / max(1, (gr | gb).sum())), input_features(ev, b, budget_of(real)), int(ev["group"][b])))
        real = {m: np.array(R[m]["real"]) for m in C.METRICS}
        box = {m: np.array(R[m]["box"]) for m in C.METRICS}
        return real, box, np.array([x[0] for x in meta]), np.array([x[1] for x in meta]), np.array([x[2] for x in meta]), np.array([x[3] for x in meta])

    real, box, prism, own_iou, feats, grp = evaluate(pop)
    np_ok = ~prism
    cands, chosen = candidate_table(real, box, np_ok)
    control, _ = candidate_table(real, box, prism)
    out = dict(population=len(pop), non_prism=int(np_ok.sum()), prism=int(prism.sum()), candidates_non_prism=cands, candidates_prism_control=control, chosen=chosen,
               own_building_iou_of_box_nonprism=dict(median=float(np.median(own_iou[np_ok])), mean=float(own_iou[np_ok].mean())))
    X = np.c_[feats, (grp[:, None] == np.unique(grp)[None]).astype(float)]
    pred = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, np_ok.astype(int),
                             cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    out["findability_auc"] = float(roc_auc_score(np_ok.astype(int), pred))
    if chosen is None:
        out["verdict"] = "NO SIGNAL: CLOSENESS ROUTE CLOSED"
    else:
        sel300 = [b for b in test300 if not C.is_prism(C.grid_of(real_pieces(ev, b)))]
        r3, b3, *_ = evaluate(sel300)
        gap, p = paired(r3[chosen], b3[chosen])
        out["confirmation"] = dict(metric=chosen, n=len(sel300), median_gap=gap, wilcoxon_p=p, replicated=bool(gap >= D2_GAP and p < ALPHA))
        out["verdict"] = "SIGNAL AMONG NON-PRISM" if out["confirmation"]["replicated"] else "SELECTION DID NOT REPLICATE"
    if a.pol:                                                         # P1 against a box at predicting its own real building, non-prism of the 300
        rows = pickle.load(open(Path(a.pol) / "gen_P_N1.pkl", "rb"))["rows"]
        pv, bx = [], []
        for row in rows:
            gr = C.grid_of(row["real"])
            if C.is_prism(gr):
                continue
            gp, gb = C.grid_of(row["blocks"]), extrude_grid(ev["fp"][int(row["building"])], row["budget"])
            pv.append(float((gr & gp).sum() / max(1, (gr | gp).sum())))
            bx.append(float((gr & gb).sum() / max(1, (gr | gb).sum())))
        out["p1_vs_box_own_iou_nonprism_300"] = dict(n=len(pv), p1_median=float(np.median(pv)), box_median=float(np.median(bx)), p1_mean=float(np.mean(pv)), box_mean=float(np.mean(bx)),
                                                      share_p1_closer=float((np.array(pv) > np.array(bx) + 1e-9).mean()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"population {len(pop)}: non-prism {int(np_ok.sum())}, prism {int(prism.sum())}")
    for m, c in cands.items():
        print(f"{m:3s} real {c['median_real']:.3f} box {c['median_box']:.3f} gap {c['median_gap']:+.4f} p {c['wilcoxon_p']:.4f} real closer {c['share_real_closer']:.2f} box closer {c['share_box_closer']:.2f} qualifies {c['qualifies']}")
    print("control (prism):", {m: round(c["median_gap"], 4) for m, c in control.items()})
    print("own IoU of box, non-prism:", out["own_building_iou_of_box_nonprism"], "| findability AUC:", round(out["findability_auc"], 3))
    print("P1 vs box own IoU:", out.get("p1_vs_box_own_iou_nonprism_300"))
    print("verdict:", out["verdict"], out.get("confirmation", ""))


def extrude(a):
    """POST-HOC (written after the original Part 0 passed): IoU of the extruded box against the same targets, next to real and P1."""
    train = dict(np.load(Path(a.data) / "train.npz"))
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(train)
    rows = pickle.load(open(Path(a.pol) / "gen_P_N1.pkl", "rb"))["rows"]
    R = {"extrude": [], "real": [], "P1": []}
    for row in rows:
        idx, sym = corpus.targets(ev["fp"][int(row["building"])])
        tgt = corpus.target_grids(idx, sym)
        for k, g in (("extrude", extrude_grid(ev["fp"][int(row["building"])], row["budget"])), ("real", C.grid_of(row["real"])), ("P1", C.grid_of(row["blocks"]))):
            R[k].append(float(corpus.closeness(g[None], tgt)[0][0]))
    R = {k: np.array(v) for k, v in R.items()}
    rng = np.random.default_rng(0)
    out = {k: dict(median=float(np.median(v)), ci95=boot_ci(v, rng), mean=float(v.mean())) for k, v in R.items()}
    out["share_extrude_ge_real"] = float((R["extrude"] >= R["real"]).mean())
    out["share_extrude_ge_P1"] = float((R["extrude"] >= R["P1"]).mean())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["select", "part0", "nonprism", "extrude"])
    for k in ("data", "out"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("pol", "rl", "selection"):
        ap.add_argument(f"--{k}", default="")
    a = ap.parse_args()
    if a.part in ("part0", "extrude") and not (a.pol and a.rl):
        ap.error("part0 and extrude need --pol and --rl")
    if a.part == "part0" and not a.selection:
        ap.error("part0 needs --selection (the output of the select step)")
    {"select": select, "part0": part0, "nonprism": nonprism, "extrude": extrude}[a.part](a)


if __name__ == "__main__":
    main()
