"""Consensus student (#186): distil the product-of-experts consensus of P1, RL and V into one network.
Pre-registration: docs/wayfinding/voxel-placement/consensus-preregistration.md

Student starts from P1 and minimises KL(c(w) || student) over 64-block pools of legal blocks. Half of each batch is
states from real train-building prefixes, half from the student's own rollouts (refreshed every ROLLOUT_EVERY steps).

Run: ./venv/bin/python scripts/voxel_placement/distill.py --data <dir> --root <vp_data> --name D3 --w 1 1 1 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import consensus as C  # noqa: E402
from scripts.voxel_placement import generate as G  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import policy as P  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402

STEPS, BATCH, LR, WARMUP, ROLLOUT_EVERY, ROLLOUT_BUILDINGS, CLIP, ACCUM = 4000, 32, 1e-4, 100, 1000, 32, 1.0, 4


def rollout(student, d, b, rng):
    """One student building on train footprint b (N=1 policy sampling, area rule, real volume budget).
    Returns the states visited: (building, prefix pieces, legal blocks)."""
    fp, fcells = d["fp"][b], L.footprint_cells(d["fp"][b])
    real = d["pcs"][int(d["offs"][b]):int(d["offs"][b + 1])]
    budget = int(((real[:, 3] // 4).astype(np.int64) ** 3).sum())
    occ, blocks, vol, t, out = np.zeros((L.GC,) * 3, bool), np.zeros((G.MAX_STEPS, 4), np.int16), 0, 0, []
    while vol < budget and t < G.MAX_STEPS:
        pos = L.legal_positions(fcells, occ, P.RULE)
        legal = L.candidate_blocks(pos)
        if len(legal) == 0:
            break
        if len(legal) >= 2:
            out.append((b, blocks[max(0, t - V.MAX_PREFIX):t].copy(), legal))
        blk = G.propose_policy(pos, lambda pool: G.score(student, fp, blocks[:t], pool), 1, rng)[0]
        L.paint(occ, blk)
        blocks[t] = blk
        vol += int(blk[3] // 4) ** 3
        t += 1
    return out


def rollout_states(student, d, rng, n_buildings=ROLLOUT_BUILDINGS):
    student.eval()
    pool = np.nonzero(np.diff(d["offs"]) > 0)[0]
    states = []
    for b in rng.choice(pool, n_buildings, replace=False):
        states += rollout(student, d, int(b), rng)
    return states


def sample_real(d, rng, n):
    pool = np.nonzero(np.diff(d["offs"]) > 0)[0]
    out = []
    while len(out) < n:
        b = int(rng.choice(pool))
        k = int(rng.integers(0, int(d["offs"][b + 1] - d["offs"][b])))
        item = C.state_at(d, b, k)
        if item:
            out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--w", type=float, nargs=3, required=True, metavar=("P1", "RL", "V"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rollout-every", type=int, default=ROLLOUT_EVERY, help="smoke runs only")
    ap.add_argument("--rollout-buildings", type=int, default=ROLLOUT_BUILDINGS, help="smoke runs only")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    d = dict(np.load(Path(a.data) / "train.npz"))
    which = [n for n, w in zip(C.TEACHERS, a.w) if w]
    teachers = C.Teachers(a.root, which)
    student = C.load_model(C.paths(a.root)["P1"], dev)
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    log, t0, rolled = [], time.time(), []
    for step in range(a.steps):
        if step % a.rollout_every == 0 and step > 0:
            rolled = rollout_states(student, d, rng, a.rollout_buildings)
        elif step == 0:
            rolled = []                                         # first phase: the student is P1, real-prefix states only
        half = BATCH // 2 if rolled else 0
        items = sample_real(d, rng, BATCH - half)
        if half:
            items += [rolled[i] for i in rng.choice(len(rolled), half, replace=len(rolled) < half)]
        student.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for chunk in np.array_split(np.arange(len(items)), ACCUM):          # same gradient as one batch, a fraction of the memory
            fp, prefix, pad, cands, mask = C.batch_tensors(d, [items[i] for i in chunk], rng)
            lp = {k: C.masked_logp(z, mask) for k, z in teachers.logits(fp, prefix, pad, cands).items()}
            target = C.consensus_logp(lp, a.w, mask) if len(which) > 1 else lp[which[0]]
            loss = C.kl(target, C.masked_logp(P.logits(student, fp, prefix, pad, cands), mask), mask).sum() / len(items)
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(student.parameters(), CLIP)
        opt.step()
        sched.step()
        log.append(step_loss)
        if (step + 1) % 100 == 0:
            print(f"[{a.name}] step {step + 1}/{a.steps} kl {np.mean(log[-100:]):.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save(student.state_dict(), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(dict(name=a.name, w=a.w, steps=a.steps, batch=BATCH, lr=LR, seed=a.seed,
                                                         seconds=time.time() - t0, loss=log), indent=1))
    print("done", a.name, time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
