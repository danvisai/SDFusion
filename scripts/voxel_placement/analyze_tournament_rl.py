"""Final scoring of the live tournament run (arm T-A), exactly the gates of docs/wayfinding/voxel-placement/tournament-rl-run-preregistration.md.

  sample : the diversity subset, 60 footprints (seed 5) x 16 samples of the trained policy (shardable, run the shards in parallel).
  score  : T0, W1, W1b, W3 (a, b, c), median footprint coverage and the verdict, from the 300 generator-test generations (generate.py ... --name TA)
           and the diversity samples.

Run: python scripts/voxel_placement/analyze_tournament_rl.py sample --data <pilot> --model <validator.pt> --policy <TA model.pt> --out <dir> --shard 0/4
     python scripts/voxel_placement/analyze_tournament_rl.py score --data <pilot> --pol <pol dir> --ta <dir with gen_TA_N1.pkl and diversity_*.pkl> --train-log <train_log.jsonl> --out <json>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import NAMES8, stats8  # noqa: E402
from scripts.voxel_placement.analyze_tournament import extrude_grid, generator_test_footprints, paired  # noqa: E402

W2_RISE, W2_SCORE_FACTOR = 0.20, 2.0
T0_RISE, W1_GAP, W_ALPHA, NEAR_IOU, NEAR_SLACK, DIV_FRAC, PAR_SLACK, COVER_MIN = 0.02, 0.02, 0.0167, 0.90, 0.15, 0.5, 0.05, 0.80
DIV_SEED, DIV_FOOTPRINTS, DIV_SAMPLES, LAST = 5, 60, 16, 5


def diversity_footprints(ev):
    return np.sort(np.random.default_rng(DIV_SEED).choice(generator_test_footprints(ev), DIV_FOOTPRINTS, replace=False))


def t0(rows):
    """Mean group-mean R of the last 5 iterations against the untouched P1's (iteration -1) + 0.02."""
    base = next(r["mean_group_R"] for r in rows if r["iter"] == -1)
    last = float(np.mean([r["mean_group_R"] for r in rows if r["iter"] >= 0][-LAST:]))
    return dict(p1_baseline=base, last5=last, needed=base + T0_RISE, passed=bool(last >= base + T0_RISE))


def verdict(t0_ok, w1, w1b, w3):
    """Order of Amendment 1 D, restricted to the gates this run scores."""
    if not t0_ok:
        return "NOT TRAINED"
    if not w1:
        return "DOES NOT WIN"
    if not w1b:
        return "WINS ONLY AS WELL AS A BOX"
    if not all(w3.values()):
        return "WINS BY COPYING OR COLLAPSE (" + ", ".join(k for k, v in w3.items() if not v) + ")"
    return "WINS (W2 not scored in this run, so not WINS AND HOLDS)"


def findings(gates):
    """One plain line per failed gate, so a failure is never hidden behind the registered verdict label."""
    return [f"{g['name']} FAILED: {g['value']:.3f}, needs {g.get('op', '>=')} {g['bar']:.3f}" + (" (waived by the owner)" if g.get("waived") else "") for g in gates if not g["passed"]]


def w2_gates(ta_ks, p1_ks, score, real_score, cover):
    """W2 (the exploit is gone), against P1: S1 and S7 KS rise at most 0.20, validator score per placement at most 2x real, median coverage at least 0.80."""
    s1, s7 = ta_ks["S1_max_height"] - p1_ks["S1_max_height"], ta_ks["S7_ground_contact_share"] - p1_ks["S7_ground_contact_share"]
    return [dict(name="W2 S1 rise", value=s1, bar=W2_RISE, op="<=", passed=bool(s1 <= W2_RISE)),
            dict(name="W2 S7 rise", value=s7, bar=W2_RISE, op="<=", passed=bool(s7 <= W2_RISE)),
            dict(name="W2 score", value=score, bar=W2_SCORE_FACTOR * real_score, op="<=", passed=bool(score <= W2_SCORE_FACTOR * real_score)),
            dict(name="W2 coverage", value=cover, bar=COVER_MIN, passed=bool(cover >= COVER_MIN))]


def arm_stats(rows, rows0, fcells, real_stats):
    """What W2 reads of one arm: KS of S1 to S8 against the real buildings, medians, completion, blocks and validator score per placement.
    (`analyze_mitigation.arm_table` also fits a classifier audit, which W2 does not use and which takes many minutes.)"""
    from scipy.stats import ks_2samp
    idx = [i for i, r in enumerate(rows0) if r["building"] in rows]
    gs = np.array([stats8(rows[rows0[i]["building"]]["blocks"], fcells[i]) for i in idx])
    sel = [rows[rows0[i]["building"]] for i in idx]
    return dict(ks={nm: float(ks_2samp(gs[:, k], real_stats[idx][:, k]).statistic) for k, nm in enumerate(NAMES8)}, median=dict(zip(NAMES8, np.median(gs, 0).tolist())),
                completion=float(np.mean([r["complete"] for r in sel])), mean_blocks=float(np.mean([len(r["blocks"]) for r in sel])),
                validator_score_per_placement=float(np.mean([r["scores"].mean() for r in sel])))


def w2(a):
    from scripts.voxel_placement.analyze_mitigation import load
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    rows0 = pickle.load(open(Path(a.base) / "gen_N0.pkl", "rb"))["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    real_score = float(np.mean([r["scores"].mean() for r in rows0]))
    arms = {"P1": arm_stats(load(Path(a.pol) / "gen_P_N1.pkl"), rows0, fcells, real_stats), "TA": arm_stats(load(Path(a.ta) / "gen_TA_N1.pkl"), rows0, fcells, real_stats)}
    gates = w2_gates(arms["TA"]["ks"], arms["P1"]["ks"], arms["TA"]["validator_score_per_placement"], real_score, arms["TA"]["median"]["S2_footprint_coverage"])
    out = dict(real_score_per_placement=real_score, arms={k: dict(ks=v["ks"], median=v["median"], completion=v["completion"], mean_blocks=v["mean_blocks"],
               validator_score_per_placement=v["validator_score_per_placement"]) for k, v in arms.items()}, gates=gates, passed=bool(all(g["passed"] for g in gates)), findings=findings(gates))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(real_score_per_placement=real_score, passed=out["passed"]), indent=1))
    for k, v in arms.items():
        print(f"{k:3s} score {v['validator_score_per_placement']:.2f}  S1 KS {v['ks']['S1_max_height']:.3f}  S7 KS {v['ks']['S7_ground_contact_share']:.3f}  coverage {v['median']['S2_footprint_coverage']:.2f}  blocks {v['mean_blocks']:.0f}")
    for g in gates:
        print(f"  {g['name']:12s} {'pass' if g['passed'] else 'FAIL'}  value {g['value']:.3f}  needs {g.get('op', '>=')} {g['bar']:.3f}")
    print("S1..S8 KS to real:", {k: {n[:2]: round(x, 2) for n, x in v["ks"].items()} for k, v in arms.items()})


def sample(a):
    import torch
    from scripts.voxel_placement import generate as G
    from scripts.voxel_placement import validator as V
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    train_sizes = np.load(Path(a.data) / "train.npz")["pcs"][:, 3]
    size_p = {s: float((train_sizes == s * 4).mean()) for s in L.SIZES}
    model, policy = V.Validator().cuda(), V.Validator().cuda()
    model.load_state_dict(torch.load(a.model, map_location="cuda"))
    policy.load_state_dict(torch.load(a.policy, map_location="cuda"))
    model.eval(), policy.eval()
    i, n = (int(x) for x in a.shard.split("/"))
    out = []
    for b in diversity_footprints(ev)[i::n]:
        real = G.real_pieces(ev, int(b))
        budget = int(((real[:, 3] // 4).astype(np.int64) ** 3).sum())
        for j in range(DIV_SAMPLES):
            blocks, _, complete, _ = G.generate(model, ev["fp"][int(b)], budget, size_p, 1, np.random.default_rng([DIV_SEED, int(b), j]), "area", None, policy)
            out.append(dict(building=int(b), sample=j, blocks=blocks, complete=bool(complete)))
        print(f"shard {a.shard}: footprint {int(b)} done ({len(out)} samples)", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(Path(a.out) / f"diversity_{i}of{n}.pkl", "wb"))


def score(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(dict(np.load(Path(a.data) / "train.npz")))
    ta = pickle.load(open(Path(a.ta) / "gen_TA_N1.pkl", "rb"))["rows"]
    p1 = pickle.load(open(Path(a.pol) / "gen_P_N1.pkl", "rb"))["rows"]
    assert [r["building"] for r in ta] == [r["building"] for r in p1] == [int(b) for b in generator_test_footprints(ev)], "arms are not on the generator-test footprints"
    names = ("real", "box", "P1", "TA")
    R = {k: [] for k in names}
    grids = {k: [] for k in names}
    for r0, r1 in zip(p1, ta):
        fp = ev["fp"][r0["building"]]
        tgt = corpus.target_grids(*corpus.targets(fp))
        g = dict(real=C.grid_of(r0["real"]), box=extrude_grid(fp, r0["budget"]), P1=C.grid_of(r0["blocks"]), TA=C.grid_of(r1["blocks"]))
        for k in names:
            R[k].append(float(corpus.closeness(g[k][None], tgt)[0][0]))
            grids[k].append(g[k])
    R = {k: np.array(v) for k, v in R.items()}
    med = {k: float(np.median(v)) for k, v in R.items()}
    w1_gap, w1_p = paired(R["TA"], R["P1"])
    w1b_gap, w1b_p = paired(R["TA"], R["box"])
    w1 = bool(w1_gap >= W1_GAP and w1_p < W_ALPHA)
    w1b = bool(w1b_gap >= W1_GAP and w1b_p < W_ALPHA)
    near = {k: float((corpus.near_copy(np.stack(grids[k])) >= NEAR_IOU).mean()) for k in ("real", "P1", "TA")}
    div_rows = [r for f in sorted(Path(a.ta).glob("diversity_*of*.pkl")) for r in pickle.load(open(f, "rb"))]
    div = None
    if div_rows:
        by = {}
        for r in div_rows:
            by.setdefault(r["building"], []).append(C.grid_of(r["blocks"]))
        assert len(by) == DIV_FOOTPRINTS and all(len(v) == DIV_SAMPLES for v in by.values()), "diversity samples are incomplete"
        within = [C.pairwise_diversity(np.stack(v)) for v in by.values()]
        target = [C.pairwise_diversity(corpus.target_grids(*corpus.targets(ev["fp"][b])).cpu().numpy()) for b in by]
        div = dict(within=float(np.mean(within)), target=float(np.mean(target)))
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in p1]
    cover = {k: float(np.median([stats8(r["blocks"], f)[NAMES8.index("S2_footprint_coverage")] for r, f in zip(rows, fcells)])) for k, rows in (("P1", p1), ("TA", ta))}
    w3 = dict(a_near_copy=bool(near["TA"] <= near["real"] + NEAR_SLACK),
              b_diversity=None if div is None else bool(div["within"] >= DIV_FRAC * div["target"]),
              c_not_above_par=bool(med["TA"] <= med["real"] + PAR_SLACK))
    log = [json.loads(x) for x in open(a.train_log)]
    T0 = t0(log)
    gates_w3 = {k: v for k, v in w3.items() if v is not None}
    div_value, div_bar = (div["within"], DIV_FRAC * div["target"]) if div else (float("nan"), float("nan"))
    gates = [dict(name="T0", value=T0["last5"], bar=T0["needed"], passed=T0["passed"], waived=bool(a.waive_t0 and not T0["passed"])),
             dict(name="W1", value=w1_gap, bar=W1_GAP, passed=w1), dict(name="W1b", value=w1b_gap, bar=W1_GAP, passed=w1b),
             dict(name="W3a", op="<=", value=near["TA"], bar=near["real"] + NEAR_SLACK, passed=w3["a_near_copy"]),
             *([dict(name="W3b", value=div_value, bar=div_bar, passed=w3["b_diversity"])] if div else []),
             dict(name="W3c", op="<=", value=med["TA"], bar=med["real"] + PAR_SLACK, passed=w3["c_not_above_par"]),
             dict(name="coverage", value=cover["TA"], bar=COVER_MIN, passed=bool(cover["TA"] >= COVER_MIN))]
    out = dict(n_footprints=len(ta), median_R=med, T0=T0, W1=dict(median_gap=w1_gap, wilcoxon_p=w1_p, passed=w1), W1b=dict(median_gap=w1b_gap, wilcoxon_p=w1b_p, passed=w1b),
               W3=dict(near_copy_share=near, diversity=div, par=med["real"], passed=w3), median_footprint_coverage=cover, coverage_ok=bool(cover["TA"] >= COVER_MIN),
               completion=dict(P1=float(np.mean([r["complete"] for r in p1])), TA=float(np.mean([r["complete"] for r in ta]))),
               verdict=verdict(T0["passed"] or a.waive_t0, w1, w1b, gates_w3), t0_waived_by_owner=bool(a.waive_t0 and not T0["passed"]), diversity_scored=div is not None,
               gates=gates, findings=findings(gates), note="W2 (S1 to S8 KS, validator score per placement) is not scored in this run; the verdict is provisional.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    np.savez(Path(a.out).with_suffix(".npz"), **{k: v for k, v in R.items()}, building=np.array([r["building"] for r in p1]))
    print(json.dumps(out, indent=1))
    print("\nGATES")
    for g in gates:
        print(f"  {g['name']:9s} {'pass' if g['passed'] else 'FAIL'}  value {g['value']:.3f}  needs {g.get('op', '>=')} {g['bar']:.3f}" + ("  (waived)" if g.get("waived") else ""))
    print("registered verdict:", out["verdict"])
    for line in out["findings"]:
        print("  -", line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["sample", "score", "w2"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    for k in ("model", "policy", "pol", "ta", "train_log"):
        ap.add_argument(f"--{k.replace('_', '-')}", default="")
    ap.add_argument("--base", default="", help="w2: dir with gen_N0.pkl (the real buildings' own placements)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--waive-t0", action="store_true", help="owner waiver: T0 is still reported as failed, but the later gates decide the verdict")
    a = ap.parse_args()
    if a.part == "sample" and not (a.model and a.policy):
        ap.error("sample needs --model and --policy")
    if a.part == "score" and not (a.pol and a.ta and a.train_log):
        ap.error("score needs --pol, --ta and --train-log")
    if a.part == "w2" and not (a.base and a.pol and a.ta):
        ap.error("w2 needs --base, --pol and --ta")
    {"sample": sample, "score": score, "w2": w2}[a.part](a)


if __name__ == "__main__":
    main()
