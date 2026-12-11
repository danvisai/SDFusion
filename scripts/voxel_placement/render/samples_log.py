"""Turns finished buildings into a step log (#186), so the viewer can replay them side by side with no trainer running.

The tournament's W3b result (16 samples of one footprint that look the same) is easiest to see as 16 agent panels with their live R.
This writes one generation whose groups are footprints and whose agents are samples of the trained policy, in the same format
`step_log.StepLog` writes during training, and serves it with `render_server.py` like any other run.

Run: python scripts/voxel_placement/render/samples_log.py --data <pilot> --ta <dir with diversity_*of*.pkl> --out <steps.ndjson> [--footprints 3]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement.analyze_tournament import extrude_grid  # noqa: E402
from scripts.voxel_placement.render.step_log import SAMPLE_EVERY, StepLog  # noqa: E402


def write_samples_log(path, corpus, ev, samples, real_of, it=0):
    """samples: {building: [block arrays]}. One generation, one watch group per building, one agent per sample."""
    groups, agents, targets = [], [], {}
    for g, (b, sams) in enumerate(samples.items()):
        fp = ev["fp"][int(b)]
        real = real_of(int(b))
        budget = int(((np.asarray(real)[:, 3] // 4).astype(np.int64) ** 3).sum())
        tg = corpus.target_grids(*corpus.targets(fp))
        box = extrude_grid(fp, budget)
        ids = list(range(len(agents), len(agents) + len(sams)))
        agents += [dict(id=i, group=g, blocks=np.asarray(s)) for i, s in zip(ids, sams)]
        targets[g] = tg
        groups.append(dict(g=g, watch=True, building=int(b), budget=budget, cells=L.footprint_cells(fp), box=box,
                           box_r=float(corpus.closeness(box[None], tg, "iou")[0][0]), targets=tg.cpu().numpy() > 0.5,
                           real=C.grid_of(real), agents=ids))
    log = StepLog(path)
    try:
        log.phase(it, "collect")
        log.begin_iter(it, groups)
        for a in agents:
            a["occ"] = np.zeros((L.GC,) * 3, bool)
        for t in range(max(len(a["blocks"]) for a in agents)):
            active = [a for a in agents if len(a["blocks"]) > t]
            for a in active:
                L.paint(a["occ"], a["blocks"][t])
            r = k = None
            if t % SAMPLE_EVERY == 0:
                r, k = np.zeros(len(active)), np.zeros(len(active), int)
                for g in {a["group"] for a in active}:
                    idx = [i for i, a in enumerate(active) if a["group"] == g]
                    rr, kk = corpus.closeness(np.stack([active[i]["occ"].reshape(-1) for i in idx]), targets[g], "iou")
                    r[idx], k[idx] = np.asarray(rr), np.asarray(kk)
            log.steps(it, t, [a["id"] for a in active], [a["blocks"][t] for a in active], r, k)
        end = {}
        for a in agents:
            R = float(np.asarray(corpus.closeness(a["occ"].reshape(-1)[None], targets[a["group"]], "iou")[0])[0])
            end[a["id"]] = dict(R=R, A=0.0, n=len(a["blocks"]), complete=True)
        log.end_iter(it, end)
    finally:
        log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ta", required=True, help="dir with the diversity_*of*.pkl shards of analyze_tournament_rl.py sample")
    ap.add_argument("--out", required=True)
    ap.add_argument("--footprints", type=int, default=3)
    a = ap.parse_args()
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    corpus = C.Corpus(dict(np.load(Path(a.data) / "train.npz")))
    by = {}
    for f in sorted(Path(a.ta).glob("diversity_*of*.pkl")):
        for r in pickle.load(open(f, "rb")):
            by.setdefault(r["building"], {})[r["sample"]] = r["blocks"]
    chosen = np.random.default_rng(0).choice(sorted(by), a.footprints, replace=False)       # a uniform draw, not chosen by outcome
    samples = {int(b): [by[int(b)][j] for j in sorted(by[int(b)])] for b in chosen}
    Path(a.out).unlink(missing_ok=True)
    write_samples_log(a.out, corpus, ev, samples, lambda b: ev["pcs"][int(ev["offs"][b]):int(ev["offs"][b + 1])])
    print("wrote", a.out, "footprints", [int(b) for b in chosen])


if __name__ == "__main__":
    main()
