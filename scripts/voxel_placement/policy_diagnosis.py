"""Why does the imitation policy lose to a box? (#186) Exactly docs/wayfinding/voxel-placement/policy-diagnosis-preregistration.md.

  rollout : one arm (a policy at a temperature) on the 192 non-prism generator-test buildings -> <out>/roll_<name>.pkl
  knn     : Q2, the neighbour predictors (nbr1, nbrB, typical, oracle) and the box, own-building IoU -> <out>/knn.json
  agree   : Q3, teacher-forced agreement of the policy's top block with the real building -> <out>/agree.json
  report  : Q1 and Q4 from the rollouts, the decision table -> <out>/report.json

Run: ./venv_tournament/bin/python scripts/voxel_placement/policy_diagnosis.py rollout --data <pilot> --policy <model.pt> --temp 0.5 --name P1_T0.5 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import generate as G  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import policy as PL  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.analyze_tournament import extrude_grid, generator_test_footprints, paired, real_pieces  # noqa: E402

SEED_OFFSET, BEAT_GAP, ALPHA, REPLICATE_TOL, INFO_GAP = 17, 0.02, 0.05, 0.03, 0.03
EARLIER_P1_MEDIAN = 0.762                                              # tournament-part0-results.md, Amendment 2 outcome
FRACS = (0.25, 0.5, 0.75)


def population(ev):
    """The 192 non-prism buildings of the 300 generator-test footprints."""
    return [int(b) for b in generator_test_footprints(ev) if not C.is_prism(C.grid_of(real_pieces(ev, int(b))))]


def own_iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float((a & b).sum() / max(1, (a | b).sum()))


@torch.no_grad()
def rollout(policy, fp, budget, rng, temp, plane=None):
    """generate.generate with no validator: pool of up to POOL uniform legal blocks, one drawn from softmax(policy / temp) (argmax if temp = 0)."""
    fcells = L.footprint_cells(fp)
    occ = np.zeros((L.GC,) * 3, bool)
    blocks = np.zeros((G.MAX_STEPS, 4), np.int16)
    vol, t = 0, 0
    while vol < budget and t < G.MAX_STEPS:
        pool = L.candidate_blocks(L.legal_positions(fcells, occ, "area"))
        if not len(pool):
            break
        if len(pool) > G.POOL:
            pool = pool[rng.choice(len(pool), G.POOL, replace=False)]
        lg = G.score(policy, fp if plane is None else plane, blocks[:t], pool).astype(np.float64)
        if temp == 0:
            pick = int(np.argmax(lg))
        else:
            p = np.exp((lg - lg.max()) / temp)
            pick = int(rng.choice(len(pool), p=p / p.sum()))
        L.paint(occ, pool[pick])
        blocks[t] = pool[pick]
        vol += (int(pool[pick][3]) // 4) ** 3
        t += 1
    return blocks[:t].copy(), vol >= budget


def load_policy(path, dev="cuda", fp_channels=1):
    m = V.Validator(fp_channels=fp_channels).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    return m.eval()


def profiles(ev, kind, regressor=None):
    """[N, 16, 16] column heights (cells) handed to a height-conditioned policy: the real ones, or the volume-consistent regressor prediction."""
    from scripts.voxel_placement import height_regressor as HR
    if kind == "real":
        return HR.column_heights(ev["pcs"], ev["offs"])[0]
    return HR.predicted_profiles(regressor or HR.VP / "height_reg/R229_s0.pt")


def cmd_rollout(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    cond = a.profile != "none"
    pol = load_policy(a.policy, fp_channels=2 if cond else 1)
    prof = profiles(ev, a.profile, a.regressor) if cond else None
    pop = population(ev)
    assert len(pop) == 192, f"population is {len(pop)}, expected 192"
    rows, t0 = [], time.time()
    for n, b in enumerate(pop):
        real = real_pieces(ev, b)
        budget = G_budget(real)
        plane = None if prof is None else PL.height_plane(ev["fp"][b], prof[b])
        for draw in range(a.draws):
            blocks, complete = rollout(pol, ev["fp"][b], budget, np.random.default_rng([SEED_OFFSET + draw, b]), a.temp, plane)
            rows.append(dict(building=b, draw=draw, budget=budget, blocks=blocks, complete=complete))
        if (n + 1) % 16 == 0:
            print(f"[{a.name}] {n + 1}/{len(pop)} {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(name=a.name, policy=a.policy, temp=a.temp, profile=a.profile, draws=a.draws, rows=rows), open(out / f"roll_{a.name}.pkl", "wb"))
    print("done", time.time() - t0, flush=True)


def G_budget(real):
    return int(((np.asarray(real)[:, 3] // 4).astype(np.int64) ** 3).sum())


def cmd_knn(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(dict(np.load(Path(a.data) / "train.npz")))
    cols = {k: [] for k in ("box", "nbr1", "nbrB", "typical", "oracle")}
    for b in population(ev):
        real = real_pieces(ev, b)
        gr = C.grid_of(real)
        idx, sym = corpus.targets(ev["fp"][b])
        tgt = corpus.target_grids(idx, sym).cpu().numpy().astype(bool)
        ious = np.array([own_iou(t, gr) for t in tgt])
        vols = tgt.sum(1)
        cols["box"].append(own_iou(extrude_grid(ev["fp"][b], G_budget(real)), gr))
        cols["nbr1"].append(float(ious[0]))                                        # topk is sorted by footprint IoU, best first
        cols["nbrB"].append(float(ious[int(np.argmin(np.abs(vols - gr.sum() * 1.0)))]))   # volume closest to the budget (= the real volume)
        cols["typical"].append(float(np.median(ious)))
        cols["oracle"].append(float(ious.max()))
    cols = {k: np.array(v) for k, v in cols.items()}
    out = {k: dict(median=float(np.median(v)), mean=float(v.mean())) for k, v in cols.items()}
    for k in ("nbr1", "nbrB", "typical", "oracle"):
        gap, p = paired(cols[k], cols["box"])
        out[k].update(gap_to_box=gap, wilcoxon_p=p, beats_box=bool(gap >= BEAT_GAP and p < ALPHA), share_closer_than_box=float((cols[k] > cols["box"] + 1e-9).mean()))
    out["oracle_minus_box_median"] = out["oracle"]["gap_to_box"]
    out["n"] = len(cols["box"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "knn.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def inside_share(real_occ, blocks):
    """Share of [m, 4] blocks (voxels) lying entirely inside the occupancy."""
    sat = np.zeros((L.GC + 1,) * 3, np.int32)
    sat[1:, 1:, 1:] = real_occ.astype(np.int32).cumsum(0).cumsum(1).cumsum(2)
    ok = []
    for x, y, z, s in (blocks // 4).astype(int):
        v = (sat[x + s, y + s, z + s] - sat[x, y + s, z + s] - sat[x + s, y, z + s] - sat[x + s, y + s, z]
             + sat[x, y, z + s] + sat[x, y + s, z] + sat[x + s, y, z] - sat[x, y, z])
        ok.append(v == s ** 3)
    return float(np.mean(ok)) if ok else float("nan")


@torch.no_grad()
def cmd_agree(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    pol = load_policy(a.policy)
    rng = np.random.default_rng(SEED_OFFSET)
    res = {f: dict(top1=[], pool=[]) for f in FRACS}
    for b in population(ev):
        real, fp = real_pieces(ev, b), ev["fp"][b]
        real_occ = L.occupancy(real)
        fcells = L.footprint_cells(fp)
        for f in FRACS:
            k = max(1, int(f * len(real)))
            prefix = real[:k]
            pool = L.candidate_blocks(L.legal_positions(fcells, L.occupancy(prefix), "area"))
            if not len(pool):
                continue
            if len(pool) > G.POOL:
                pool = pool[rng.choice(len(pool), G.POOL, replace=False)]
            lg = G.score(pol, fp, prefix, pool)
            res[f]["top1"].append(inside_share(real_occ, pool[int(np.argmax(lg))][None]))
            res[f]["pool"].append(inside_share(real_occ, pool))
    out = {}
    for f, v in res.items():
        t, p = float(np.mean(v["top1"])), float(np.mean(v["pool"]))
        out[str(f)] = dict(n=len(v["top1"]), top1_inside=t, pool_inside=p, lift=t / p if p > 0 else None)
    result = json.loads((Path(a.policy).parent / "result.json").read_text())
    tl = [r["train_loss"] for r in result["train_log"]]
    out["train_loss"] = tl
    out["last_two_epochs_relative_drop"] = float((tl[-2] - tl[-1]) / tl[-2]) if len(tl) >= 2 else None
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "agree.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def columns(g):
    g = np.asarray(g, bool).reshape(L.GC, L.GC, L.GC)
    return g.any(1), g.sum(1)


def decompose(gen, gr):
    cg, hg = columns(gen)
    cr, hr = columns(gr)
    both = cg & cr
    return (float(both.sum() / max(1, cr.sum())), float(both.sum() / max(1, cg.sum())),
            float(np.abs(hg[both] - hr[both]).mean()) if both.any() else float("nan"))


def cmd_report(a):
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    pop = population(ev)
    real = [C.grid_of(real_pieces(ev, b)) for b in pop]
    box = [extrude_grid(ev["fp"][b], G_budget(real_pieces(ev, b))) for b in pop]
    own_box = np.array([own_iou(g, r) for g, r in zip(box, real)])
    arms, rolls = {}, {}
    for f in sorted(Path(a.out).glob("roll_*.pkl")):
        d = pickle.load(open(f, "rb"))
        if d.get("draws", 1) != 1:                                    # multi-draw arms are scored by analyze_height_conditioning.py
            continue
        assert [r["building"] for r in d["rows"]] == pop, f"{f.name}: footprints differ"
        rolls[d["name"]] = d
    for name, d in rolls.items():
        gens = [C.grid_of(r["blocks"]) for r in d["rows"]]
        own = np.array([own_iou(g, r) for g, r in zip(gens, real)])
        gap, p = paired(own, own_box)
        arms[name] = dict(temp=d["temp"], median_own_iou=float(np.median(own)), mean_own_iou=float(own.mean()), gap_to_box=gap, wilcoxon_p=p,
                          share_closer_than_box=float((own > own_box + 1e-9).mean()), complete_share=float(np.mean([r["complete"] for r in d["rows"]])))
    dec = {}
    for name, gens in {"box": box, **{n: [C.grid_of(r["blocks"]) for r in rolls[n]["rows"]] for n in ("P1_T1",) if n in rolls}}.items():
        cov, prec, herr = zip(*[decompose(g, r) for g, r in zip(gens, real)])
        dec[name] = dict(column_coverage=float(np.median(cov)), column_precision=float(np.median(prec)), median_height_error_cells=float(np.nanmedian(herr)))
    out = dict(n=len(pop), box_median_own_iou=float(np.median(own_box)), arms=arms, decomposition=dec)
    p1 = [n for n in arms if n.startswith("P1_T") and arms[n]["temp"] < 1]
    out["replicate_ok"] = bool("P1_T1" in arms and abs(arms["P1_T1"]["median_own_iou"] - EARLIER_P1_MEDIAN) <= REPLICATE_TOL)
    out["decoding_beats_box"] = {n: bool(arms[n]["gap_to_box"] >= BEAT_GAP and arms[n]["wilcoxon_p"] < ALPHA / 3) for n in p1}
    knn = json.loads((Path(a.out) / "knn.json").read_text()) if (Path(a.out) / "knn.json").exists() else None
    if not out["replicate_ok"]:
        out["diagnosis"] = "HARNESS DID NOT REPLICATE: nothing read"
    elif any(out["decoding_beats_box"].values()):
        out["diagnosis"] = "DECODING"
    elif knn is None:
        out["diagnosis"] = "Q2 NOT RUN"
    elif knn["oracle_minus_box_median"] < INFO_GAP:
        out["diagnosis"] = "INFORMATION-LIMITED"
    else:
        out["diagnosis"] = "POLICY-LIMITED"
    out["retrieval_beats_box"] = bool(knn and (knn["nbr1"]["beats_box"] or knn["nbrB"]["beats_box"]))
    (Path(a.out) / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rollout", "knn", "agree", "report"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default="")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--name", default="")
    ap.add_argument("--profile", choices=["none", "pred", "real"], default="none", help="height plane given to a height-conditioned policy")
    ap.add_argument("--regressor", default="", help="height regressor weights for --profile pred (default R229 seed 0)")
    ap.add_argument("--draws", type=int, default=1, help="rollouts per building (seed offset SEED_OFFSET + draw)")
    a = ap.parse_args()
    {"rollout": cmd_rollout, "knn": cmd_knn, "agree": cmd_agree, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
