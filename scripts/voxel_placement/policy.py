"""Placement policy (#186 policy step): rank the legal next blocks, trained on real build sequences.
Pre-registration: docs/wayfinding/voxel-placement/policy-preregistration.md

Same architecture as the validator, one candidate per forward pass. Listwise loss: the real next block against
uniformly drawn legal (support-area rule) alternatives for the same state.

Run: ./venv/bin/python scripts/voxel_placement/policy.py --data <dir> --out <dir> [--baseline-only]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402

N_NEG, STEPS_PER_BUILDING, EVAL_N, EVAL_SET, TOPK = 15, 8, 4000, 512, 5
RULE = "area"                 # the support rule every legal set in this step uses


def height_plane(fp, h):
    """[2, 64, 64] float32: the footprint and, in every 4 x 4 footprint cell, the column height h[x, z] / 16 (h in cells, [16, 16]); 0 elsewhere."""
    fp = np.asarray(fp, np.float32)
    plane = np.kron(np.asarray(h, np.float32) / 16.0, np.ones((4, 4), np.float32)) * fp
    return np.stack([fp, plane])


def state(d, b, k):
    """(the k placed pieces before the k-th real piece, the legal candidate blocks under the area rule)."""
    pcs = d["pcs"][int(d["offs"][b]):int(d["offs"][b]) + k]
    fcells = L.footprint_cells(d["fp"][b])
    occ = L.occupancy(pcs)
    return pcs, L.candidate_blocks(L.legal_positions(fcells, occ, RULE))


def others_of(legal, at):
    """Indices of every legal block except the real one (at is its index in `legal`)."""
    return np.delete(np.arange(len(legal)), at)


def find(legal, real):
    hit = np.nonzero((legal == real[None]).all(axis=1))[0]
    return int(hit[0]) if len(hit) else -1


class Train(torch.utils.data.Dataset):
    """One item = a random state of a random train building: (footprint, prefix, [real, 15 legal others])."""

    def __init__(self, d, seed, n_states=0, heights=None):
        self.d, self.seed, self.n_states, self.heights = d, seed, n_states, heights   # heights [N, 16, 16] real column heights: add the height plane
        self.buildings = np.nonzero(np.diff(d["offs"]) > 0)[0]
        self.rng = None

    def __len__(self):
        return self.n_states or len(self.buildings) * STEPS_PER_BUILDING

    def __getitem__(self, _):
        if self.rng is None:
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng([self.seed, info.id if info else 0, torch.initial_seed() % (2 ** 31)])
        d, rng = self.d, self.rng
        while True:
            b = int(rng.choice(self.buildings))
            n = int(d["offs"][b + 1] - d["offs"][b])
            k = int(rng.integers(0, n))
            pcs, legal = state(d, b, k)
            real = d["pcs"][int(d["offs"][b]) + k]
            at = find(legal, real)
            if at < 0 or len(legal) < 2:                    # the real block is not legal under the area rule: skip
                continue
            others = others_of(legal, at)
            pick = rng.choice(others, N_NEG, replace=len(others) < N_NEG)
            cands = np.concatenate([real[None], legal[pick]])
            fp = d["fp"][b] if self.heights is None else height_plane(d["fp"][b], self.heights[b])
            return fp, pcs[-V.MAX_PREFIX:], cands


def collate(batch):
    n, longest = len(batch), max(max(len(p) for _, p, _ in batch), 1)
    prefix = np.zeros((n, longest, 4), np.float32)
    pad = np.ones((n, longest), bool)
    for i, (_, p, _) in enumerate(batch):
        prefix[i, :len(p)] = p
        pad[i, :len(p)] = False
    return (torch.from_numpy(np.stack([f for f, _, _ in batch]).astype(np.float32)), torch.from_numpy(prefix),
            torch.from_numpy(pad), torch.from_numpy(np.stack([c for _, _, c in batch]).astype(np.float32)))


def logits(model, fp, prefix, pad, cands):
    """[E, C] logits: every candidate against its own state's prefix."""
    e, c = cands.shape[:2]
    blocks = torch.cat([prefix.repeat_interleave(c, 0), cands.reshape(e * c, 1, 4)], 1)
    pad_all = torch.cat([pad.repeat_interleave(c, 0), torch.zeros(e * c, 1, dtype=torch.bool, device=pad.device)], 1)
    is_cand = torch.zeros_like(pad_all)
    is_cand[:, -1] = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model(fp.repeat_interleave(c, 0), blocks, pad_all, is_cand)
    return z.float().view(e, c)


def eval_set(ev, seed=0):
    """Fixed held-out examples: EVAL_N real next blocks (label 1 rows) whose real block is legal under the area rule,
    each with a candidate set of the real block plus up to EVAL_SET - 1 uniform legal others."""
    rng = np.random.default_rng(seed)
    pos = np.nonzero(ev["label"] == 1)[0]
    pos = rng.permutation(pos)[:EVAL_N]
    items, skipped = [], 0
    for i in pos:
        b, k = int(ev["b"][i]), int(ev["k"][i])
        pcs, legal = state(ev, b, k)
        real = ev["cand"][i]
        at = find(legal, real)
        if at < 0:
            skipped += 1
            continue
        others = others_of(legal, at)
        if len(others) > EVAL_SET - 1:
            others = rng.choice(others, EVAL_SET - 1, replace=False)
        items.append((b, pcs[-V.MAX_PREFIX:], np.concatenate([real[None], legal[others]])))
    return items, skipped


def baseline(items):
    """Exact expected top-K accuracy of a uniformly random ranking of each candidate set."""
    return float(np.mean([min(1.0, TOPK / len(c)) for _, _, c in items]))


@torch.no_grad()
def evaluate(model, ev, items, dev="cuda", heights=None):
    model.eval()
    top1, topk = [], []
    for b, p, c in items:
        fp = ev["fp"][b] if heights is None else height_plane(ev["fp"][b], heights[b])
        fp = torch.from_numpy(fp.astype(np.float32))[None].to(dev)
        prefix = torch.from_numpy(p.astype(np.float32).reshape(-1, 4))[None].to(dev)
        pad = torch.zeros(1, prefix.shape[1], dtype=torch.bool, device=dev)
        z = logits(model, fp, prefix, pad, torch.from_numpy(c.astype(np.float32))[None].to(dev))[0]
        rank = int((z > z[0]).sum())
        top1.append(rank == 0)
        topk.append(rank < TOPK)
    return float(np.mean(top1)), float(np.mean(topk))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32, help="states per batch (16 candidates each)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--epoch-states", type=int, default=0, help="states per epoch (default 8 per train building); scale-up runs fix the compute")
    ap.add_argument("--height-plane", action="store_true", help="condition on the real column-height plane (height-conditioning-preregistration.md)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke runs only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    ev = dict(np.load(Path(a.data) / "eval.npz"))
    items, skipped = eval_set(ev)
    base = dict(n_eval=len(items), skipped_real_illegal=skipped, share_real_legal=len(items) / (len(items) + skipped),
                mean_set_size=float(np.mean([len(c) for _, _, c in items])), random_top5=baseline(items),
                random_top1=float(np.mean([1 / len(c) for _, _, c in items])))
    print(json.dumps(base), flush=True)
    if a.baseline_only:
        (out / "baseline.json").write_text(json.dumps(base, indent=1))
        return
    torch.manual_seed(a.seed)
    train = dict(np.load(Path(a.data) / "train.npz"))
    from scripts.voxel_placement.height_regressor import column_heights
    tr_h = column_heights(train["pcs"], train["offs"])[0] if a.height_plane else None
    ev_h = column_heights(ev["pcs"], ev["offs"])[0] if a.height_plane else None
    ds = Train(train, a.seed, a.epoch_states, tr_h)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, drop_last=True, num_workers=a.workers,
                                     collate_fn=collate, persistent_workers=True, prefetch_factor=4)
    model = V.Validator(fp_channels=2 if a.height_plane else 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    step, t0, log = 0, time.time(), []
    target = torch.zeros(a.batch, dtype=torch.long, device=dev)       # the real block is always candidate 0
    for epoch in range(a.epochs):
        model.train()
        run = []
        for fp, prefix, pad, cands in dl:
            fp, prefix, pad, cands = (t.to(dev, non_blocking=True) for t in (fp, prefix, pad, cands))
            loss = F.cross_entropy(logits(model, fp, prefix, pad, cands), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(loss.item())
            step += 1
            if step % 200 == 0:
                print(f"[policy] epoch {epoch} step {step}/{total} loss {np.mean(run[-200:]):.4f} {time.time() - t0:.0f}s", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        log.append(dict(epoch=epoch, train_loss=float(np.mean(run))))
        torch.save(model.state_dict(), out / "model.pt")
        if a.max_steps and step >= a.max_steps:
            break
    top1, top5 = evaluate(model, ev, items, heights=ev_h)
    res = dict(baseline=base, top1=top1, top5=top5, top5_ratio=top5 / base["random_top5"], top1_ratio=top1 / base["random_top1"],
               epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed, height_plane=a.height_plane, steps=total, train_seconds=time.time() - t0, train_log=log)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("top1", "top5", "top5_ratio")}), flush=True)


if __name__ == "__main__":
    main()
