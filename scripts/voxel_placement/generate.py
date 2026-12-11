"""Generator test (#186): best-of-N block placement against the frozen validator.
Pre-registration: docs/wayfinding/voxel-placement/generator-test-preregistration.md

One arm per process (N proposals per step; N = 1 is the random-legal control). Writes, per footprint, the placed
block list and the validator score of each placement. Also scores the real buildings' own placements (--real).

Run: ./venv/bin/python scripts/voxel_placement/generate.py --data <dir> --model <model.pt> --n 64 --out <dir>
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
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402

PER_GROUP, MAX_STEPS, CHUNK, POOL = 25, 800, 256, 512


def pick_footprints(ev, seed=0):
    """25 random eval buildings per group, among those with at least one coarse piece (65 of 2,400 have none, so
    they have no volume budget and no real reference)."""
    rng = np.random.default_rng(seed)
    has_pieces = np.diff(ev["offs"]) > 0
    out = []
    for g in np.unique(ev["group"]):
        out += list(rng.choice(np.nonzero((ev["group"] == g) & has_pieces)[0], PER_GROUP, replace=False))
    return np.array(sorted(out))


def real_pieces(ev, b):
    return ev["pcs"][int(ev["offs"][b]):int(ev["offs"][b + 1])]


@torch.no_grad()
def score(model, fp, prefix, cands, dev="cuda", amp=True):
    """Validator logit of each candidate against one shared prefix (last 512 blocks, as in training).

    Builds the batch directly instead of through V.collate (the candidates share the prefix, so there is no
    padding); test_generate.py checks it matches the collate path."""
    prefix = torch.from_numpy(np.ascontiguousarray(prefix[-V.MAX_PREFIX:])).to(dev, torch.float32)
    fp_t = torch.from_numpy(fp).to(dev, torch.float32)
    out = []
    for s in range(0, len(cands), CHUNK):
        c = torch.from_numpy(np.ascontiguousarray(cands[s:s + CHUNK])).to(dev, torch.float32)
        n = len(c)
        blocks = torch.cat([prefix.expand(n, -1, -1), c[:, None, :]], 1)
        pad = torch.zeros(n, blocks.shape[1], dtype=torch.bool, device=dev)
        is_cand = torch.zeros_like(pad)
        is_cand[:, -1] = True
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z = model(fp_t.unsqueeze(0).expand(n, *fp_t.shape), blocks, pad, is_cand)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def score_real(model, fp, pieces, dev="cuda"):
    """Score each real piece against the real prefix before it (the stored order is a random legal order)."""
    out = []
    for s in range(0, len(pieces), CHUNK):
        batch = [(fp, pieces[max(0, t - V.MAX_PREFIX):t], pieces[t], 0) for t in range(s, min(len(pieces), s + CHUNK))]
        fp_, blocks, pad, is_cand, _ = V.collate(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(fp_.to(dev), blocks.to(dev), pad.to(dev), is_cand.to(dev))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def candidate_penalty(nov, occ_t, fc_t, cells, sizes, mu, sd, dev="cuda"):
    """Novelty penalty in sd units of each candidate's resulting state (occupancy after placing it)."""
    ar = torch.arange(L.GC, device=dev)
    c = torch.from_numpy(cells).to(dev)
    sz = torch.from_numpy(sizes.astype(np.int64)).to(dev)
    i, j, k, w = (c[:, 0, None, None, None], c[:, 1, None, None, None], c[:, 2, None, None, None], sz[:, None, None, None])
    X, Y, Z = ar[None, :, None, None], ar[None, None, :, None], ar[None, None, None, :]
    placed = (X >= i) & (X < i + w) & (Y >= j) & (Y < j + w) & (Z >= k) & (Z < k + w)
    with torch.no_grad():
        err = nov.err(occ_t[None] | placed, fc_t[None].expand(len(sz), -1, -1))
    return ((err - mu) / sd).clamp(min=0).cpu().numpy()


def propose_random(pos, avail, size_p, n, rng):
    """n blocks: size from the empirical size prior, then a uniform legal position of that size."""
    p = np.array([size_p[s] for s in avail])
    sizes = rng.choice(avail, size=n, p=p / p.sum())
    cands = np.zeros((n, 4), np.int16)
    for s in avail:
        m = sizes == s
        if m.any():
            cands[m, :3] = pos[s][rng.integers(0, len(pos[s]), m.sum())] * 4
    cands[:, 3] = sizes * 4
    return cands


def propose_policy(pos, logit_fn, n, rng):
    """n blocks drawn from the softmax of logit_fn over up to POOL uniformly sampled legal blocks."""
    pool = L.candidate_blocks(pos)
    if len(pool) > POOL:
        pool = pool[rng.choice(len(pool), POOL, replace=False)]
    lg = logit_fn(pool).astype(np.float64)
    pr = np.exp(lg - lg.max())
    return pool[rng.choice(len(pool), size=n, p=pr / pr.sum())]


def generate(model, fp, budget, size_p, n, rng, rule="pilot", reward=None, policy=None):
    """Place blocks until the coarse volume reaches `budget` cells, nothing is legal, or MAX_STEPS.

    reward: None (validator logit only) or dict(z_mean, z_sd, lam, beta, nov, mu, sd). R = z - lam*pen + beta*dG.
    policy: None (random proposals from the size prior) or a trained placement policy; proposals are then n draws
    from the softmax of its logits over up to POOL uniformly sampled legal blocks (policy step pre-registration)."""
    fcells = L.footprint_cells(fp)
    occ = np.zeros((L.GC,) * 3, bool)
    blocks = np.zeros((MAX_STEPS, 4), np.int16)
    scores, vol, t = [], 0, 0
    comp = []                                                   # per step: z, pen, dG of the chosen, differs-from-z-choice
    if reward is not None and reward["lam"] > 0:
        fc_t = torch.from_numpy(fcells).to("cuda")
    while vol < budget and t < MAX_STEPS:
        pos = L.legal_positions(fcells, occ, rule)
        avail = [s for s in L.SIZES if len(pos[s])]
        if not avail:
            break
        if policy is not None:
            cands = propose_policy(pos, lambda pool: score(policy, fp, blocks[:t], pool), n, rng)
        else:
            cands = propose_random(pos, avail, size_p, n, rng)
        cells, sizes = cands[:, :3].astype(np.int64) // 4, cands[:, 3].astype(np.int64) // 4
        sc = score(model, fp, blocks[:t], cands)
        if reward is None:
            z, pen, dg, total = sc, np.zeros(n), np.zeros(n), sc
        else:
            z = (sc - reward["z_mean"]) / reward["z_sd"]
            pen = (candidate_penalty(reward["nov"], torch.from_numpy(occ).to("cuda"), fc_t, cells, sizes, reward["mu"], reward["sd"])
                   if reward["lam"] > 0 else np.zeros(n))
            dg = (sizes.astype(np.float64) ** 2) * (cells[:, 1] == 0)
            total = z - reward["lam"] * pen + reward["beta"] * dg
        best = int(np.argmax(total))                           # n = 1 is the random control; ties go to the first
        i, j, k = (int(v) for v in cells[best])
        s = int(sizes[best])
        occ[i:i + s, j:j + s, k:k + s] = True
        blocks[t] = cands[best]
        scores.append(float(sc[best]))
        comp.append((float(z[best]), float(pen[best]), float(dg[best]), float(best != int(np.argmax(z)))))
        vol += s ** 3
        t += 1
    return blocks[:t].copy(), np.array(scores), vol >= budget, np.array(comp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, required=True, help="proposals per step; 0 = score the real placements only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke runs only")
    ap.add_argument("--name", default="", help="reward arm label; empty = the validator-only baseline")
    ap.add_argument("--rule", default="pilot", choices=["pilot", "area", "cover", "taper"])
    ap.add_argument("--lam", type=float, default=0.0, help="novelty penalty weight")
    ap.add_argument("--beta", type=float, default=0.0, help="ground-cell bonus weight")
    ap.add_argument("--policy", default="", help="policy model.pt: proposals come from it instead of the size prior")
    ap.add_argument("--subset", default="", help="JSON list of building ids to generate (default: all 300 generator-test footprints)")
    ap.add_argument("--novelty", default="", help="dir with novelty.pt and constants.json (needed for lam > 0 or any named arm)")
    a = ap.parse_args()
    dev = "cuda"
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    train_sizes = np.load(Path(a.data) / "train.npz")["pcs"][:, 3]
    size_p = {s: float((train_sizes == s * 4).mean()) for s in L.SIZES}
    print("proposal size shares (cells):", size_p, flush=True)
    model = V.Validator().to(dev)
    model.load_state_dict(torch.load(a.model, map_location=dev))
    model.eval()
    reward = None
    if (a.lam > 0 or a.beta > 0) and not a.novelty:
        ap.error("--lam and --beta need --novelty (the reward constants live there)")
    policy = None
    if a.policy:
        policy = V.Validator().to(dev)
        policy.load_state_dict(torch.load(a.policy, map_location=dev))
        policy.eval()
    if a.novelty:                                   # reward shaping needs the novelty model; --name is only a label
        from scripts.voxel_placement.novelty import Novelty
        consts = json.loads((Path(a.novelty) / "constants.json").read_text())
        nov = Novelty().to(dev)
        nov.load_state_dict(torch.load(Path(a.novelty) / "novelty.pt", map_location=dev))
        nov.eval()
        reward = dict(consts, lam=a.lam, beta=a.beta, nov=nov)
        print("reward arm", a.name, "rule", a.rule, "lam", a.lam, "beta", a.beta, consts, flush=True)
    chosen = np.array(json.loads(Path(a.subset).read_text())) if a.subset else pick_footprints(ev)
    chosen = chosen[:a.limit or None]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for n_done, b in enumerate(chosen):
        fp, real = ev["fp"][b], real_pieces(ev, int(b))
        row = dict(building=int(b), group=int(ev["group"][b]), real=real,
                   budget=int(((real[:, 3] // 4).astype(np.int64) ** 3).sum()))
        if a.n == 0:
            row["scores"] = score_real(model, fp, real)
        else:
            rng = np.random.default_rng(1000003 * a.n + int(b))
            row["blocks"], row["scores"], row["complete"], row["components"] = generate(model, fp, row["budget"], size_p, a.n, rng, a.rule, reward, policy)
        rows.append(row)
        if (n_done + 1) % 10 == 0:
            print(f"[N={a.n}] {n_done + 1}/{len(chosen)} {time.time() - t0:.0f}s", flush=True)
    tag = f"gen_{a.name}_N{a.n}.pkl" if a.name else f"gen_N{a.n}.pkl"
    pickle.dump(dict(n=a.n, rows=rows, size_p=size_p, name=a.name, rule=a.rule, lam=a.lam, beta=a.beta), open(out / tag, "wb"))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
