"""Is building shape predictable from footprint and budget? (#186) Exactly docs/wayfinding/voxel-placement/height-predictability-preregistration.md.

A small CNN predicts column heights from the footprint, the volume budget and the source city, and is compared with the extruded box and a
footprint-matched neighbour profile on the held-out eval buildings.

  train : train one arm (R24 = pilot train, R229 = v2 train) for one seed -> <out>/<arm>_s<seed>.pt and a validation log
  eval  : score every trained seed and the baselines on the test buildings, apply the gates -> <out>/result.json

Run: ./venv_tournament/bin/python scripts/voxel_placement/height_regressor.py train --arm R24 --seed 0 --out <dir>
     ./venv_tournament/bin/python scripts/voxel_placement/height_regressor.py eval --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_cdt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import closeness as C  # noqa: E402
from scripts.voxel_placement import legal_mask as L  # noqa: E402

VP = Path("/scratch/gilbreth/dsimhadr/GenerativeTowns/vp_data")
GC, N_GROUPS, MAX_H = 16, 15, 16
ARMS = {"R24": dict(data="pilot", epochs=40), "R229": dict(data="pilot_v2", epochs=10)}
SEEDS = (0, 1, 2)
BATCH, LR, WD, VAL_FRAC = 256, 1e-3, 1e-4, 0.10
I1_MIN, I2_MIN, I3_MIN, BOOT = 0.05, 0.10, 0.01, 10000


# ---------------------------------------------------------------- data

def map_groups(ids, src_names, dst_names):
    """Map group ids of one npz (indexing its own name list) to ids of another list, by name. Raises KeyError for a name that is missing."""
    lut = {}
    for i, name in enumerate(src_names):
        if name not in dst_names:
            raise KeyError(f"group {name!r} is not in the destination list")
        lut[i] = dst_names.index(name)
    return np.array([lut[int(i)] for i in ids], np.int64)


def column_heights(pcs, offs):
    """[N, 16, 16] number of occupied cells per (x, z) column, from non-overlapping pieces, with a 2D difference array; and the volume budget [N]."""
    n = len(offs) - 1
    b = np.repeat(np.arange(n), np.diff(offs))
    x, y, z, s = (pcs[:, i].astype(np.int64) // 4 for i in range(4))
    w = s.astype(np.float64)
    size = n * 17 * 17
    d = np.zeros(size)
    for dx, dz, sign in ((0, 0, 1), (1, 0, -1), (0, 1, -1), (1, 1, 1)):
        flat = b * 289 + (x + dx * s) * 17 + (z + dz * s)
        d += sign * np.bincount(flat, weights=w, minlength=size)
    h = d.reshape(n, 17, 17).cumsum(1).cumsum(2)[:, :GC, :GC]
    budget = np.bincount(b, weights=(s ** 3).astype(np.float64), minlength=n)
    return np.rint(h).astype(np.int16), budget


def prepare(npz, group_names, train_names):
    """Arrays for one split: footprint cells, real heights, budget, group (train ids), boundary distance, usable flag."""
    d = np.load(npz)
    fc = d["fp"].reshape(len(d["fp"]), GC, 4, GC, 4).all(axis=(2, 4))
    h, budget = column_heights(d["pcs"], d["offs"])
    mask = fc & (h > 0)
    dist = np.zeros(fc.shape, np.float32)
    for i in range(len(fc)):
        if fc[i].any():
            dist[i] = distance_transform_cdt(np.pad(fc[i], 1), metric="chessboard")[1:-1, 1:-1]
    return dict(fc=fc, h=h, budget=budget, mask=mask, dist=dist / 8.0, group=map_groups(d["group"], group_names, train_names),
                usable=(np.diff(d["offs"]) > 0) & mask.any((1, 2)), npz=d)


def check_heights_against_paint(npz, n=300):
    """Runtime guard on the no-overlap assumption: the difference-array heights equal the painted grids' column counts."""
    d = np.load(npz)
    h, _ = column_heights(d["pcs"], d["offs"])
    for b in range(min(n, len(d["offs"]) - 1)):
        g = C.grid_of(d["pcs"][int(d["offs"][b]):int(d["offs"][b + 1])]).reshape(GC, GC, GC)
        assert (g.sum(1) == h[b]).all(), f"building {b}: pieces overlap or heights differ"


# ---------------------------------------------------------------- model

def box_height(budget, fc):
    """clip(round(budget / footprint cells), 1, 16) per building; np.rint rounds half to even like Python's round (analyze_tournament.extrude_grid)."""
    area = np.maximum(fc.reshape(len(fc), -1).sum(1), 1)
    return np.clip(np.rint(budget / area), 1, MAX_H)


def finalize(h_hat, fc, budget):
    """Volume-consistent heights: rescale the prediction to spend the budget over the footprint cells, round, clip to [1, 16]. Predictions are floored
    at 0.1 first so the sum is positive; a footprint with no cells stays empty."""
    h_hat = np.maximum(h_hat, 0.1) * fc
    tot = np.maximum(h_hat.reshape(len(h_hat), -1).sum(1), 1e-9)
    return np.clip(np.rint(h_hat * (budget / tot)[:, None, None]), 1, MAX_H) * fc


def make_input(fc, dist, budget, group):
    """[N, 20, 16, 16] torch input planes; all arguments are torch tensors on one device."""
    n = len(fc)
    area = fc.flatten(1).sum(1).clamp(min=1)
    bh = (budget / area).round().clamp(1, MAX_H)
    const = lambda v: v.view(n, 1, 1, 1).expand(n, 1, GC, GC)
    onehot = F.one_hot(group, N_GROUPS).float().view(n, N_GROUPS, 1, 1).expand(n, N_GROUPS, GC, GC)
    return torch.cat([fc[:, None], (fc * bh.view(n, 1, 1))[:, None] / MAX_H, const(budget / 4096.0), const(area / 256.0), dist[:, None], onehot], 1), bh


class Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.bn, self.conv = nn.BatchNorm2d(c), nn.Conv2d(c, c, 3, padding=dil, dilation=dil)

    def forward(self, x):
        return x + self.conv(F.relu(self.bn(x)))


class HeightNet(nn.Module):
    """Residual CNN: six dilated 3x3 blocks (1, 2, 4, 1, 2, 4), 128 channels; the output plane is a correction added to the box height."""

    def __init__(self, c_in=5 + N_GROUPS, c=128):
        super().__init__()
        self.inp = nn.Conv2d(c_in, c, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(c, d) for d in (1, 2, 4, 1, 2, 4)])
        self.out = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, 1, 1))

    def forward(self, x, box_plane):
        return box_plane + self.out(self.blocks(self.inp(x)))[:, 0]


def sym2d(a, j):
    """Symmetry j in 0..7 of a [..., 16, 16] tensor over (x, z): flip x if j >= 4, then rotate k = j % 4 quarter turns (as corpus_lookup.symmetries)."""
    if j >= 4:
        a = torch.flip(a, (-2,))
    return torch.rot90(a, j % 4, (-2, -1))


def to_gpu(d, idx, dev):
    t = lambda a, dt: torch.as_tensor(np.asarray(a)[idx], dtype=dt, device=dev)
    return dict(fc=t(d["fc"], torch.float32), h=t(d["h"], torch.float32), mask=t(d["mask"], torch.float32), dist=t(d["dist"], torch.float32),
                budget=t(d["budget"], torch.float32), group=t(d["group"], torch.long))


def forward(model, g, sym=0):
    """h_hat [N, 16, 16] for a GPU batch dict; sym applies the same symmetry to inputs and the box plane (training augmentation)."""
    x, bh = make_input(g["fc"], g["dist"], g["budget"], g["group"])
    box = g["fc"] * bh.view(-1, 1, 1)
    if sym:
        x, box = sym2d(x, sym), sym2d(box, sym)
    return model(x, box)                       # inputs and targets are both transformed in training, so no inverse is needed


@torch.no_grad()
def predict(model, d, idx, dev="cuda"):
    model.eval()
    out = []
    for s in range(0, len(idx), 2048):
        out.append(forward(model, to_gpu(d, idx[s:s + 2048], dev)).float().cpu().numpy())
    return np.concatenate(out)


def predicted_profiles(weights, dev="cuda"):
    """[N, 16, 16] volume-consistent rounded heights of one trained regressor for every pilot eval building (what a deployed agent would be given)."""
    names = json.loads((VP / "pilot_v2/meta.json").read_text())["train"]["groups"]
    eval_names = json.loads((VP / "pilot/meta.json").read_text())["eval"]["groups"]
    te = prepare(VP / "pilot/eval.npz", eval_names, names)
    model = HeightNet().to(dev)
    model.load_state_dict(torch.load(weights, map_location=dev))
    return finalize(predict(model, te, np.arange(len(te["fc"])), dev), te["fc"], te["budget"])


def height_error(h_pred, d, idx):
    """Per building: mean over footprint-and-occupied columns of |predicted - real height|, in cells."""
    m = d["mask"][idx]
    return (np.abs(h_pred - d["h"][idx]) * m).sum((1, 2)) / m.sum((1, 2))


def train(arm, seed, out, dev="cuda"):
    cfg = ARMS[arm]
    groups = json.loads((VP / "pilot_v2/meta.json").read_text())["train"]["groups"]
    tr = prepare(VP / cfg["data"] / "train.npz", groups, groups)
    use = np.nonzero(tr["usable"])[0]
    rng = np.random.default_rng(0)                                         # the validation split is fixed (seed 0) for every seed of an arm
    perm = rng.permutation(use)
    nval = int(VAL_FRAC * len(use))
    val_idx, tr_idx = np.sort(perm[:nval]), perm[nval:]
    gtr = to_gpu(tr, tr_idx, dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HeightNet().to(dev)
    steps = cfg["epochs"] * (len(tr_idx) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, log, t0, step = (1e9, None), [], time.time(), 0
    gen = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(cfg["epochs"]):
        model.train()
        order = torch.randperm(len(tr_idx), device=dev, generator=gen)
        for s in range(0, len(order) - BATCH + 1, BATCH):
            b = order[s:s + BATCH]
            g = {k: v[b] for k, v in gtr.items()}
            sym = int(torch.randint(0, 8, (1,), device=dev, generator=gen))
            h_hat = forward(model, g, sym)
            tgt, msk = (sym2d(g["h"], sym), sym2d(g["mask"], sym)) if sym else (g["h"], g["mask"])
            loss = ((h_hat - tgt).abs() * msk).sum() / msk.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        pred = predict(model, tr, val_idx, dev)
        e = float(height_error(finalize(pred, tr["fc"][val_idx], tr["budget"][val_idx]), tr, val_idx).mean())
        e_box = float(height_error(box_height(tr["budget"][val_idx], tr["fc"][val_idx])[:, None, None] * tr["fc"][val_idx], tr, val_idx).mean())
        log.append(dict(epoch=ep, train_loss=float(loss), val_E=e, val_E_box=e_box, seconds=time.time() - t0))
        print(f"[{arm} s{seed}] epoch {ep} val E {e:.4f} (box {e_box:.4f}) {time.time() - t0:.0f}s", flush=True)
        if e < best[0]:
            best = (e, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    Path(out).mkdir(parents=True, exist_ok=True)
    torch.save(best[1], Path(out) / f"{arm}_s{seed}.pt")
    (Path(out) / f"{arm}_s{seed}.json").write_text(json.dumps(dict(arm=arm, seed=seed, best_epoch=best[2], best_val_E=best[0], n_train=int(len(tr_idx)),
                                                                      n_val=int(nval), log=log), indent=1))


# ---------------------------------------------------------------- evaluation

def boot_mean_ci(d, rng):
    i = rng.integers(0, len(d), (BOOT, len(d)))
    m = d[i].mean(1)
    return float(d.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def gate(d, minimum, rng):
    mean, ci = boot_mean_ci(d, rng)
    return dict(mean=mean, ci95=ci, passed=bool(mean >= minimum and ci[0] > 0))


def own_iou(h, fc, real_grids):
    """IoU between the column-filled building (y < h on footprint cells) and the real 16^3 grids [N, 4096]."""
    y = np.arange(GC)[None, None, :, None]
    g = ((y < h[:, :, None, :]) & (fc[:, :, None, :] > 0)).reshape(len(h), -1)
    inter = (g & real_grids).sum(1)
    return inter / np.maximum((g | real_grids).sum(1), 1)


def nn_profile(corpus, fp, fc, budget):
    """Mean height of the 50 footprint-matched aligned targets per column (all-column mean where none occupies it), then volume-consistent."""
    idx, sym = corpus.targets(fp)
    h = corpus.target_grids(idx, sym).cpu().numpy().reshape(-1, GC, GC, GC).sum(2)               # [50, x, z]
    occ = h > 0
    mean = np.where(occ.any(0), (h * occ).sum(0) / np.maximum(occ.sum(0), 1), h[occ].mean() if occ.any() else 1.0)
    return finalize(mean[None], fc[None], np.array([budget]))[0]


def evaluate(out):
    out = Path(out)
    names = json.loads((VP / "pilot_v2/meta.json").read_text())["train"]["groups"]
    eval_names = json.loads((VP / "pilot/meta.json").read_text())["eval"]["groups"]
    te = prepare(VP / "pilot/eval.npz", eval_names, names)
    ev = te["npz"]
    idx = np.nonzero(te["usable"])[0]
    pieces = [ev["pcs"][int(ev["offs"][b]):int(ev["offs"][b + 1])] for b in idx]
    real = np.stack([C.grid_of(p) for p in pieces])
    prism = np.array([C.is_prism(g) for g in real])
    fc, budget = te["fc"][idx], te["budget"][idx]
    from scripts.voxel_placement.analyze_tournament import generator_test_footprints
    in192 = np.isin(idx, generator_test_footprints(dict(ev))) & ~prism
    rng = np.random.default_rng(0)

    def errs(h):
        return height_error(h, te, idx)

    box = box_height(budget, fc)[:, None, None] * fc
    E = dict(box=errs(box))
    I = dict(box=own_iou(box, fc, real))
    corpus = C.Corpus(dict(np.load(VP / "pilot/train.npz")))
    nnp = np.stack([nn_profile(corpus, ev["fp"][b], fc[i].astype(float), budget[i]) for i, b in enumerate(idx)])
    E["nn_profile"], I["nn_profile"] = errs(nnp), own_iou(nnp, fc, real)
    result = dict(n_test=int(len(idx)), n_non_prism=int((~prism).sum()), n_prism=int(prism.sum()), n_192=int(in192.sum()),
                  excluded_unusable=int(len(te["usable"]) - te["usable"].sum()), arms={}, baselines={})
    for k in ("box", "nn_profile"):
        result["baselines"][k] = dict(E_all=float(E[k].mean()), E_non_prism=float(E[k][~prism].mean()), E_prism=float(E[k][prism].mean()), E_192=float(E[k][in192].mean()),
                                      iou_all=float(I[k].mean()), iou_non_prism=float(I[k][~prism].mean()), iou_192=float(I[k][in192].mean()))
    roll = VP / "policy_diag/roll_P1_T1.pkl"
    if roll.exists():                                          # registered "also reported": P1 at T = 1 on the 192, same E definition
        import pickle
        pos = {int(b): i for i, b in enumerate(idx)}
        rows = [r for r in pickle.load(open(roll, "rb"))["rows"] if int(r["building"]) in pos]
        hp = np.stack([C.grid_of(r["blocks"]).reshape(GC, GC, GC).sum(1) for r in rows]).astype(float)
        sel = np.array([pos[int(r["building"])] for r in rows])
        m = te["mask"][idx][sel]
        e_p1 = (np.abs(hp - te["h"][idx][sel]) * m).sum((1, 2)) / m.sum((1, 2))
        result["baselines"]["P1_T1"] = dict(n=len(rows), E_192=float(e_p1.mean()), E_192_box_same_buildings=float(E["box"][sel].mean()))
    cities = np.array([names[g] for g in te["group"][idx]])
    for arm in ARMS:
        seeds = []
        for seed in SEEDS:
            path = out / f"{arm}_s{seed}.pt"
            if not path.exists():
                continue
            model = HeightNet().cuda()
            model.load_state_dict(torch.load(path))
            raw = predict(model, te, idx)
            h = finalize(raw, fc, budget)
            e, i_ = errs(h), own_iou(h, fc, real)
            d_e, d_i = E["box"] - e, i_ - I["box"]
            i1, i2, i3 = gate(d_e, I1_MIN, rng), gate(d_e[~prism], I2_MIN, rng), gate(d_i, I3_MIN, rng)
            gain = (np.abs(box - te["h"][idx]) - np.abs(h - te["h"][idx])) * te["mask"][idx]
            bnd = (te["dist"][idx] * 8 <= 1.0) & (te["mask"][idx] > 0)
            seeds.append(dict(seed=seed, I1_all=i1, I2_non_prism=i2, I3_iou_all=i3, passed_all_three=bool(i1["passed"] and i2["passed"] and i3["passed"]),
                              E_all=float(e.mean()), E_non_prism=float(e[~prism].mean()), E_prism=float(e[prism].mean()), E_192=float(e[in192].mean()),
                              iou_all=float(i_.mean()), iou_non_prism=float(i_[~prism].mean()),
                              E_unrounded_all=float(errs(np.clip(raw * fc, 0, MAX_H)).mean()),
                              gain_share_on_boundary_columns=float(gain[bnd].sum() / max(gain.sum(), 1e-9)),
                              delta_E_prism=float((E["box"] - e)[prism].mean()),
                              delta_E_by_city={c: float((E["box"] - e)[cities == c].mean()) for c in sorted(set(cities))}))
        if seeds:
            n_pass = sum(s["passed_all_three"] for s in seeds)
            result["arms"][arm] = dict(seeds=seeds, n_seeds=len(seeds), seeds_passing_all_three=n_pass,
                                       majority_gates={g: sum(s[g]["passed"] for s in seeds) * 2 > len(seeds) for g in ("I1_all", "I2_non_prism", "I3_iou_all")},
                                       passed=bool(n_pass * 2 > len(seeds)))
    arms = result["arms"]
    if not arms:
        result["verdict"] = "NO ARMS TRAINED"
    elif arms.get("R24", {}).get("passed"):
        result["verdict"] = "PREDICTABLE"
    elif arms.get("R229", {}).get("passed"):
        result["verdict"] = "PREDICTABLE WITH MORE DATA"
    elif all(not any(a["majority_gates"].values()) for a in arms.values()):
        result["verdict"] = "NO GAIN FOUND"
    else:
        result["verdict"] = "MIXED"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=1))
    for arm, a in arms.items():
        print(arm, "passed" if a["passed"] else "not passed", "| majority gates", a["majority_gates"])
        for s in a["seeds"]:
            print(f"  seed {s['seed']}: dE all {s['I1_all']['mean']:+.3f} {s['I1_all']['ci95']} | non-prism {s['I2_non_prism']['mean']:+.3f} | dIoU {s['I3_iou_all']['mean']:+.4f}")
    print("VERDICT:", result["verdict"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--arm", choices=list(ARMS), default="R24")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    train(a.arm, a.seed, a.out) if a.cmd == "train" else evaluate(a.out)


if __name__ == "__main__":
    main()
