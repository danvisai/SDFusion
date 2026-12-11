"""Train one validator pilot arm and score it once on the eval buildings (#186).

Arms (pre-registered): A theta=0.10 (primary), B theta=0 (plain BCE), C theta=0.30, D arm A with shuffled train
labels (harness control). One fixed schedule, one scoring at the end; no checkpoint is selected on eval.

Run: ./venv/bin/python scripts/voxel_placement/train_validator.py --data <dir> --arm A --out <dir>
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
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.metrics import pilot_metrics  # noqa: E402

ARMS = {"A": dict(theta=0.10, shuffle=False), "B": dict(theta=0.0, shuffle=False),
        "C": dict(theta=0.30, shuffle=False), "D": dict(theta=0.10, shuffle=True)}


@torch.no_grad()
def score(model, ds, device, batch=512):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=6, collate_fn=V.collate)
    out = []
    for fp, blocks, pad, is_cand, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(fp.to(device), blocks.to(device), pad.to(device), is_cand.to(device))
        out.append(z.float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", default="none", choices=["none", "face", "near", "all"], help="prefix ablation")
    ap.add_argument("--heightmap", action="store_true", help="add the prefix height map as a footprint channel")
    ap.add_argument("--max-train", type=int, default=0, help="smoke runs only")
    a = ap.parse_args()
    arm = ARMS[a.arm]
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    data = Path(a.data)
    train = V.Examples(data / "train.npz", mask=a.mask, heightmap=a.heightmap)
    if arm["shuffle"]:
        train.label = rng.permutation(train.label)
    if a.max_train:
        keep = rng.permutation(len(train))[:a.max_train]
        train = torch.utils.data.Subset(train, keep)
    ev = V.Examples(data / "eval.npz", mask=a.mask, heightmap=a.heightmap)

    model = V.Validator(fp_channels=2 if a.heightmap else 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    dl = torch.utils.data.DataLoader(train, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=6,
                                     collate_fn=V.collate, persistent_workers=True)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    log, step, t0 = [], 0, time.time()
    for epoch in range(a.epochs):
        model.train()
        run = []
        for fp, blocks, pad, is_cand, y in dl:
            fp, blocks, pad, is_cand, y = (t.to(device, non_blocking=True) for t in (fp, blocks, pad, is_cand, y))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(fp, blocks, pad, is_cand)
            loss = V.pu_loss(z.float(), y, arm["theta"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(loss.item())
            step += 1
            if step % 200 == 0:
                print(f"[{a.arm}] epoch {epoch} step {step}/{total} loss {np.mean(run[-200:]):.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        log.append(dict(epoch=epoch, train_loss=float(np.mean(run))))
        torch.save(model.state_dict(), out / "model.pt")

    scores = score(model, ev, device)
    np.save(out / "eval_scores.npy", scores)
    grp = {int(p): int(ev.group[b]) for p, b in zip(ev.pid, ev.b)}
    m = pilot_metrics(ev.pid, ev.label, scores, group_of_pid=grp.get)
    res = dict(arm=a.arm, mask=a.mask, heightmap=a.heightmap, **arm, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed, steps=total,
               train_seconds=time.time() - t0, train_log=log, eval=m)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: m[k] for k in ("n_prefixes", "M1_auc", "M2_paired_acc", "M3_top1_of_8")}), flush=True)


if __name__ == "__main__":
    main()
