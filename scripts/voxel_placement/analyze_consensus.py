"""Stage A of the consensus step (#186): gates A1 to A4 and the selection rule, exactly as in
docs/wayfinding/voxel-placement/consensus-preregistration.md.

Run: ./venv/bin/python scripts/voxel_placement/analyze_consensus.py --data <dir> --root <vp_data> --base <gen dir> --out <json>
Expects <root>/consensus/{split.json,teacher_kl.json}, models in <root>/consensus/models/<name>/model.pt and
dev generations in <root>/consensus/gen/gen_<name>_N1.pkl.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import consensus as C  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import policy as P  # noqa: E402
from scripts.voxel_placement.analyze_mitigation import arm_table, load, stats8  # noqa: E402
from scripts.voxel_placement.check_generated_legal import illegal_blocks  # noqa: E402

STUDENTS = {"D0": (1, 0, 0), "D1": (1, 1, 0), "D2": (1, 0, 1), "D3": (1, 1, 1), "D4": (2, 1, 1), "D5": (1, .5, .5)}
MERGES = ("M1", "M1b", "M2")
S1_MAX, S7_MAX, COVER_MIN, SCORE_LO, SCORE_HI, KL_CONSENSUS_MAX = 0.40, 0.30, 0.80, 3.2, 7.73, 0.10


@torch.no_grad()
def closeness(root, data, name, w, matrix, batch=16):
    """A4 on the dev real-prefix states: mean KL(c || student) and, per teacher, KL(q_i || student) against the mean of
    KL(q_i || q_j) over the other two teachers (recorded in teacher_kl.json)."""
    ev = dict(np.load(Path(data) / "eval.npz"))
    dev = json.loads((Path(root) / "consensus/split.json").read_text())["dev"]
    rng = np.random.default_rng(0)
    items = C.real_states(ev, dev, C.STATES_PER_BUILDING, rng)
    teachers = C.Teachers(root)
    student = C.load_model(Path(root) / "consensus/models" / name / "model.pt")
    k_c, k_i = [], {n: [] for n in C.TEACHERS}
    for s in range(0, len(items), batch):
        fp, prefix, pad, cands, mask = C.batch_tensors(ev, items[s:s + batch], rng)
        lp = {k: C.masked_logp(z, mask) for k, z in teachers.logits(fp, prefix, pad, cands).items()}
        ls = C.masked_logp(P.logits(student, fp, prefix, pad, cands), mask)
        k_c += C.kl(C.consensus_logp(lp, w, mask), ls, mask).tolist()
        for n in C.TEACHERS:
            k_i[n] += C.kl(lp[n], ls, mask).tolist()
    res = dict(kl_consensus=float(np.mean(k_c)), kl_to_teacher={n: float(np.mean(v)) for n, v in k_i.items()})
    res["teacher_gap"] = {n: float(np.mean([matrix[f"{n}||{m}"] for m in C.TEACHERS if m != n])) for n in C.TEACHERS}
    res["nearer_than_others"] = {n: res["kl_to_teacher"][n] < res["teacher_gap"][n] for n in C.TEACHERS}
    res["pass"] = bool(res["kl_consensus"] <= KL_CONSENSUS_MAX and all(res["nearer_than_others"].values()))
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "root", "base", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    split = json.loads((root / "consensus/split.json").read_text())
    matrix = json.loads((root / "consensus/teacher_kl.json").read_text())["kl"]
    with open(Path(a.base) / "gen_N0.pkl", "rb") as f:
        rows0 = pickle.load(f)["rows"]
    fcells = [L.footprint_cells(ev["fp"][r["building"]]) for r in rows0]
    real_stats = np.array([stats8(r["real"], f) for r, f in zip(rows0, fcells)])
    res = dict(arms={})
    for name in list(STUDENTS) + list(MERGES):
        p = root / "consensus/gen" / f"gen_{name}_N1.pkl"
        if not p.exists():
            continue
        rows = load(p)
        assert set(rows) == set(split["dev"]), f"{name}: generated buildings are not the dev set"
        t = arm_table(rows, rows0, fcells, real_stats)
        n_blocks, n_bad = illegal_blocks(ev, rows.values())
        gates = dict(A1=n_bad == 0, A2=bool(t["ks"]["S1_max_height"] <= S1_MAX and t["ks"]["S7_ground_contact_share"] <= S7_MAX
                                              and t["median"]["S2_footprint_coverage"] >= COVER_MIN),
                     A3=SCORE_LO <= t["validator_score_per_placement"] <= SCORE_HI)
        row = dict(table=t, illegal=n_bad, blocks_checked=n_blocks, median_ks=float(np.median(list(t["ks"].values()))))
        if name in STUDENTS:
            row["closeness"] = closeness(root, a.data, name, STUDENTS[name], matrix)
            gates["A4"] = row["closeness"]["pass"]
        row["gates"] = {k: bool(v) for k, v in gates.items()}
        row["passes"] = all(row["gates"].values())
        res["arms"][name] = row
    passing = {n: r for n, r in res["arms"].items() if r["passes"]}
    if passing:
        res["selected"] = min(passing, key=lambda n: (passing[n]["median_ks"], -passing[n]["table"]["validator_score_per_placement"]))
        res["verdict"] = "CANDIDATE SELECTED"
    else:
        trained = [r for n, r in res["arms"].items() if n in STUDENTS]
        shape_ok = [r for r in trained if all(r["gates"][g] for g in ("A1", "A2", "A3"))]
        res["verdict"] = "NOT A CONSENSUS" if shape_ok and not any(r["gates"]["A4"] for r in shape_ok) else "CONSENSUS FAILS STATISTICS"
    Path(a.out).write_text(json.dumps(res, indent=1))
    for n, r in res["arms"].items():
        t = r["table"]
        print(n, r["gates"], "S1 KS", round(t["ks"]["S1_max_height"], 2), "S7 KS", round(t["ks"]["S7_ground_contact_share"], 2),
              "cover", round(t["median"]["S2_footprint_coverage"], 2), "score", round(t["validator_score_per_placement"], 2),
              "median KS", round(r["median_ks"], 2), "pass", r["passes"])
    print(res.get("selected"), res["verdict"])


if __name__ == "__main__":
    main()
