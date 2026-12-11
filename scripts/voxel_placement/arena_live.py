"""Live arena (#186): while a policy trains, every new checkpoint plays N agents on the same footprints in parallel; each
agent builds a whole building, scored by own-building IoU against the real one. Writes arena.json next to arena.html and
serves both. This is a viewer of rollouts from the current checkpoint, NOT RL training: nothing here updates the policy.

Run: ./venv_tournament/bin/python scripts/voxel_placement/arena_live.py --data <pilot> --ckpt <model.pt> --log <train.log> --ref-log <P1 train.log> --out <dir> --port 8765
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import policy_diagnosis as PD  # noqa: E402
from scripts.voxel_placement import policy as PL  # noqa: E402
from scripts.voxel_placement.analyze_tournament import extrude_grid, real_pieces  # noqa: E402

N_AGENTS, N_FOOTPRINTS, TEMP = 6, 3, 1.0


def loss_curve(log):
    pts = []
    for line in Path(log).read_text().splitlines():
        m = re.match(r"\[policy\] epoch (\d+) step (\d+)/(\d+) loss ([0-9.]+)", line)
        if m:
            pts.append((int(m[2]) / int(m[3]), float(m[4])))
    return pts


def own_iou(a, b):
    return PD.own_iou(a, b)


SDF = Path("/scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion/data/real_massing_v1/real.h5")


def real_mesh(row, step=2):
    """Smooth surface of the real building: marching cubes on its 64^3 signed distance field, shifted exactly as the dataset's
    G.anchor shifts the occupancy (so it lies on the voxel view), faces wound counter-clockwise seen from outside."""
    import h5py
    from skimage.measure import marching_cubes
    with h5py.File(SDF, "r") as h:
        sdf = np.asarray(h["sdf"][int(row)])
    occ = sdf <= 0
    lo = [int(np.nonzero(occ.any(axis=tuple(a for a in range(3) if a != d)))[0][0]) for d in range(3)]
    sdf = np.roll(sdf, [-v for v in lo], axis=(0, 1, 2))
    sub = np.pad(sdf[::step, ::step, ::step], 1, constant_values=float(sdf.max()))   # step 2: ~4x fewer triangles, planar walls are exact
    v, f, nrm, _ = marching_cubes(sub, 0.0, spacing=(step,) * 3)
    v = v - step
    tri = v[f]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (face_n * nrm[f].mean(1)).sum(1) > 0                       # skimage's default normals descend the field, i.e. point INTO the building (sdf < 0 inside)
    f[flip] = f[flip][:, ::-1]
    return dict(v=np.round(v, 2).ravel().tolist(), f=f.ravel().tolist())


def play(policy, ev, prof, b, seed):
    fp, real = ev["fp"][b], real_pieces(ev, b)
    budget = PD.G_budget(real)
    plane = PL.height_plane(fp, prof[b])
    grid_real = C.grid_of(real)
    agents = []
    for a in range(N_AGENTS):
        blocks, complete = PD.rollout(policy, fp, budget, np.random.default_rng([seed, b, a]), TEMP, plane)
        agents.append(dict(blocks=blocks.astype(int).tolist(), iou=own_iou(C.grid_of(blocks), grid_real), complete=bool(complete)))
    box = own_iou(extrude_grid(fp, budget), grid_real)
    cells = fp.reshape(16, 4, 16, 4).all((1, 3))
    return dict(building=int(b), budget=budget, cells=cells.astype(int).tolist(), real=real.astype(int).tolist(),
                agents=agents, box_iou=box, winner=int(np.argmax([x["iou"] for x in agents])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--ref-log", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--profile", default="pred", choices=["pred", "real", "none"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).with_name("arena.html"), out / "arena.html")
    class NoCache(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):                                         # the page and meshes change under a live URL: never serve a stale copy
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *args):
            pass

    handler = functools.partial(NoCache, directory=str(out))
    srv = http.server.ThreadingHTTPServer(("0.0.0.0", a.port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving {out} on port {a.port}", flush=True)
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    pop = PD.population(ev)[:N_FOOTPRINTS]
    prof = PD.profiles(ev, a.profile)
    for b in pop:
        (out / f"mesh_{int(b)}.json").write_text(json.dumps(real_mesh(ev["row"][b])))
    ckpt, seen, rounds = Path(a.ckpt), 0.0, 0
    while True:
        curve = loss_curve(a.log)
        ref = loss_curve(a.ref_log) if a.ref_log else []
        state = dict(updated=time.time(), loss=curve, ref_loss=ref, rounds=rounds)
        m = ckpt.stat().st_mtime if ckpt.exists() else 0
        if m > seen:
            time.sleep(5)                                              # let the checkpoint finish writing
            try:
                pol = PD.load_policy(str(ckpt), fp_channels=2)
                t0 = time.time()
                rounds += 1
                state.update(rounds=rounds, ckpt_time=m, footprints=[play(pol, ev, prof, b, 1000 + rounds) for b in pop],
                             arena_seconds=time.time() - t0, step_fraction=curve[-1][0] if curve else 0)
                seen = m
                keep = {k: state[k] for k in ("footprints", "ckpt_time", "arena_seconds", "step_fraction")}
                (out / "arena_last.json").write_text(json.dumps(keep))
                print(f"round {rounds} done in {time.time() - t0:.0f}s", flush=True)
            except Exception as e:                                     # a half-written checkpoint: retry next loop
                print("arena round failed:", repr(e), flush=True)
        elif (out / "arena_last.json").exists():
            state.update(json.loads((out / "arena_last.json").read_text()))
        tmp = out / "arena.json.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(out / "arena.json")
        time.sleep(20)


if __name__ == "__main__":
    main()
