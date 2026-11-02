"""Reward training (#186): fine-tune the imitation policy with the frozen validator's score as the reward.
Pre-registration: docs/wayfinding/voxel-placement/rl-preregistration.md

Myopic policy gradient (discount 0): advantage = normalised (validator z - beta * KL to the imitation policy) of each
placement. 8 episodes are stepped in lockstep so every policy and validator call is batched.

Run: ./venv/bin/python scripts/voxel_placement/rl_policy.py --data <dir> --policy <model.pt> --validator <model.pt> \
         --constants <constants.json> --beta 0.0 --out <dir>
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
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.policy import RULE, logits  # noqa: E402

POOL, EPISODES, ITERS, MAX_STEPS = 64, 8, 60, 800
MINIBATCH, MICRO, PASSES = 256, 8, 2


def load_model(path, dev):
    m = V.Validator().to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    return m


def pad_prefixes(prefixes):
    longest = max(max(len(p) for p in prefixes), 1)
    prefix = np.zeros((len(prefixes), longest, 4), np.float32)
    pad = np.ones((len(prefixes), longest), bool)
    for i, p in enumerate(prefixes):
        prefix[i, :len(p)] = p
        pad[i, :len(p)] = False
    return torch.from_numpy(prefix), torch.from_numpy(pad)


def batch_tensors(fps, prefixes, pools, dev):
    prefix, pad = pad_prefixes(prefixes)
    return (torch.from_numpy(np.stack(fps).astype(np.float32)).to(dev), prefix.to(dev), pad.to(dev),
            torch.from_numpy(np.stack(pools).astype(np.float32)).to(dev))


def masked_logp(z, mask):
    return torch.log_softmax(z.masked_fill(~mask, -1e9), dim=-1)


@torch.no_grad()
def collect(d, buildings, policy, ref, val, consts, beta, rng, gen, dev):
    """Step EPISODES random train buildings to the end. Returns the step records and per-episode summaries."""
    envs = []
    for b in rng.choice(buildings, EPISODES, replace=False):
        pcs = d["pcs"][int(d["offs"][b]):int(d["offs"][b + 1])]
        envs.append(dict(b=int(b), fp=d["fp"][b], fcells=L.footprint_cells(d["fp"][b]), occ=np.zeros((L.GC,) * 3, bool),
                         blocks=np.zeros((MAX_STEPS, 4), np.int16), t=0, vol=0, budget=int(((pcs[:, 3] // 4).astype(np.int64) ** 3).sum()),
                         done=False, z=[], complete=False))
    steps = []
    while True:
        active, pools, masks = [], [], []
        for e in envs:
            if e["done"]:
                continue
            if e["vol"] >= e["budget"] or e["t"] >= MAX_STEPS:
                e["done"], e["complete"] = True, e["vol"] >= e["budget"]
                continue
            pool = L.candidate_blocks(L.legal_positions(e["fcells"], e["occ"], RULE))
            if len(pool) == 0:
                e["done"] = True
                continue
            if len(pool) > POOL:
                pool = pool[rng.choice(len(pool), POOL, replace=False)]
            mask = np.zeros(POOL, bool)
            mask[:len(pool)] = True
            pools.append(np.concatenate([pool, np.repeat(pool[:1], POOL - len(pool), axis=0)]))
            masks.append(mask)
            active.append(e)
        if not active:
            break
        prefixes = [e["blocks"][max(0, e["t"] - V.MAX_PREFIX):e["t"]] for e in active]
        fp, prefix, pad, cands = batch_tensors([e["fp"] for e in active], prefixes, pools, dev)
        mask_t = torch.from_numpy(np.stack(masks)).to(dev)
        logp = masked_logp(logits(policy, fp, prefix, pad, cands), mask_t)
        act = torch.multinomial(logp.exp(), 1, generator=gen)[:, 0]
        ref_logp = masked_logp(logits(ref, fp, prefix, pad, cands), mask_t)
        chosen = cands[torch.arange(len(active)), act]
        raw = logits(val, fp, prefix, pad, chosen[:, None, :])[:, 0].cpu().numpy()
        z = (raw - consts["z_mean"]) / consts["z_sd"]
        kl = (logp[torch.arange(len(active)), act] - ref_logp[torch.arange(len(active)), act]).cpu().numpy()
        act_np, logp_old = act.cpu().numpy(), logp[torch.arange(len(active)), act].cpu().numpy()
        for i, e in enumerate(active):
            blk = pools[i][act_np[i]]
            s = int(blk[3]) // 4
            L.paint(e["occ"], blk)
            e["blocks"][e["t"]] = blk
            e["t"] += 1
            e["vol"] += s ** 3
            e["z"].append(float(z[i]))
            steps.append(dict(b=e["b"], prefix=prefixes[i].copy(), pool=pools[i], mask=masks[i], act=int(act_np[i]),
                              z=float(z[i]), raw=float(raw[i]), kl=float(kl[i]), logp_old=float(logp_old[i]), size=s))
    heights = [int(np.where(e["occ"].any(axis=(0, 2)))[0].max()) + 1 if e["t"] else 0 for e in envs]
    return steps, dict(complete=float(np.mean([e["complete"] for e in envs])), height=float(np.mean(heights)),
                       blocks=float(np.mean([e["t"] for e in envs])))


def update(d, steps, policy, ref, beta, opt, dev, rng):
    r = np.array([s["z"] - beta * s["kl"] for s in steps])
    adv = (r - r.mean()) / (r.std() + 1e-6)
    order = np.concatenate([rng.permutation(len(steps)) for _ in range(PASSES)])
    policy.train()
    losses = []
    for start in range(0, len(order) - MINIBATCH + 1, MINIBATCH):
        opt.zero_grad(set_to_none=True)
        mb = order[start:start + MINIBATCH]
        total = 0.0
        for m0 in range(0, MINIBATCH, MICRO):
            idx = mb[m0:m0 + MICRO]
            fp, prefix, pad, cands = batch_tensors([d["fp"][steps[i]["b"]] for i in idx], [steps[i]["prefix"] for i in idx],
                                                    [steps[i]["pool"] for i in idx], dev)
            mask = torch.from_numpy(np.stack([steps[i]["mask"] for i in idx])).to(dev)
            act = torch.tensor([steps[i]["act"] for i in idx], device=dev)
            lp = masked_logp(logits(policy, fp, prefix, pad, cands), mask)[torch.arange(len(idx)), act]
            loss = -(torch.tensor(adv[idx], device=dev, dtype=torch.float32) * lp).sum() / MINIBATCH
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        losses.append(total)
    policy.eval()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--validator", required=True)
    ap.add_argument("--constants", required=True)
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(Path(a.data) / "train.npz"))
    buildings = np.nonzero(np.diff(d["offs"]) > 0)[0]
    consts = json.loads(Path(a.constants).read_text())
    torch.manual_seed(a.seed)
    rng, gen = np.random.default_rng(a.seed), torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    policy, ref, val = (load_model(p, dev) for p in (a.policy, a.policy, a.validator))
    for m in (ref, val):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    policy.eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.01)
    log, t0 = [], time.time()
    for it in range(a.iters):
        steps, eps = collect(d, buildings, policy, ref, val, consts, a.beta, rng, gen, dev)
        loss = update(d, steps, policy, ref, a.beta, opt, dev, rng)
        rec = dict(iter=it, steps=len(steps), mean_z=float(np.mean([s["z"] for s in steps])), mean_raw=float(np.mean([s["raw"] for s in steps])),
                   mean_kl=float(np.mean([s["kl"] for s in steps])), mean_size_cells=float(np.mean([s["size"] for s in steps])),
                   loss=loss, seconds=time.time() - t0, **eps)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        (out / "train_log.json").write_text(json.dumps(log, indent=1))
        if (it + 1) % 10 == 0:
            torch.save(policy.state_dict(), out / "model.pt")
    torch.save(policy.state_dict(), out / "model.pt")
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
