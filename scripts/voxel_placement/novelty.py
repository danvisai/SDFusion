"""Novelty penalty for the reward-mitigation test (#186): a random-network-distillation style error model fitted on real
states, plus the validator's z-score constants and the pre-registered detector check.
Pre-registration: docs/wayfinding/voxel-placement/reward-mitigation-preregistration.md

State = occupancy after placing the candidate (16^3 cells) + the footprint (16x16 cells, tiled over height).

Run: ./venv/bin/python scripts/voxel_placement/novelty.py --data <dir> --model <validator model.pt> --gen <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import legal_mask as L  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.train_validator import score as val_score  # noqa: E402

N_FIT, N_CALIB, N_CHECK, EPOCHS, SEED = 60000, 6000, 6000, 30, 0


def target_net():
    return nn.Sequential(nn.Conv3d(2, 16, 3, 2, 1), nn.GELU(), nn.Conv3d(16, 32, 3, 2, 1), nn.GELU(),
                         nn.Flatten(), nn.Linear(32 * 64, 64))


def predictor_net():
    return nn.Sequential(nn.Conv3d(2, 32, 3, 2, 1), nn.GELU(), nn.Conv3d(32, 64, 3, 2, 1), nn.GELU(),
                         nn.Flatten(), nn.Linear(64 * 64, 128), nn.GELU(), nn.Linear(128, 64))


class Novelty(nn.Module):
    """err(state) = mean squared difference between a fixed random target and a predictor fitted on real states."""

    def __init__(self):
        super().__init__()
        self.target, self.predictor = target_net(), predictor_net()
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.register_buffer("t_mean", torch.zeros(64))
        self.register_buffer("t_std", torch.ones(64))

    def features(self, occ, fcells):
        """occ [n, 16, 16, 16] bool (x, y, z); fcells [n, 16, 16] bool (x, z)."""
        f = fcells[:, :, None, :].expand(-1, -1, L.GC, -1)
        return torch.stack([occ.float(), f.float()], 1)

    def err(self, occ, fcells):
        x = self.features(occ, fcells)
        with torch.no_grad():
            t = (self.target(x) - self.t_mean) / self.t_std
        return ((self.predictor(x) - t) ** 2).mean(1)


def paint(blocks):
    occ = np.zeros((L.GC,) * 3, bool)
    for x, y, z, s in blocks.astype(int) // 4:
        occ[x:x + s, y:y + s, z:z + s] = True
    return occ


def real_states(z, idx):
    """Occupancy after the real next piece, for positive examples `idx` of an .npz dict."""
    occ = np.zeros((len(idx), L.GC, L.GC, L.GC), bool)
    fc = np.zeros((len(idx), L.GC, L.GC), bool)
    for n, i in enumerate(idx):
        b, k = int(z["b"][i]), int(z["k"][i])
        start = int(z["offs"][b])
        occ[n] = paint(np.vstack([z["pcs"][start:start + k], z["cand"][i][None]]))
        fc[n] = L.footprint_cells(z["fp"][b])
    return occ, fc


def generated_states(gen_pkl, ev_fp, per_building, rng):
    occ, fc = [], []
    for row in pickle.load(open(gen_pkl, "rb"))["rows"]:
        blocks = row["blocks"]
        for t in rng.choice(len(blocks), min(per_building, len(blocks)), replace=False):
            occ.append(paint(blocks[:t + 1]))
            fc.append(L.footprint_cells(ev_fp[row["building"]]))
    return np.stack(occ), np.stack(fc)


@torch.no_grad()
def errors(model, occ, fc, dev="cuda", batch=1024):
    out = []
    for s in range(0, len(occ), batch):
        out.append(model.err(torch.from_numpy(occ[s:s + batch]).to(dev), torch.from_numpy(fc[s:s + batch]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, ev = dict(np.load(Path(a.data) / "train.npz")), dict(np.load(Path(a.data) / "eval.npz"))

    # validator z-score constants: 20,000 random train positives
    ds = V.Examples(Path(a.data) / "train.npz")
    pos = np.nonzero(ds.label == 1)[0]
    sel = rng.choice(pos, 20000, replace=False)
    validator = V.Validator().to(dev)
    validator.load_state_dict(torch.load(a.model, map_location=dev))
    zs = val_score(validator, torch.utils.data.Subset(ds, sel), dev)
    consts = dict(z_mean=float(zs.mean()), z_sd=float(zs.std()))
    del validator

    # novelty model: fit on 90% of train buildings, calibrate on the other 10%
    nb = len(train["offs"]) - 1
    perm = rng.permutation(nb)
    fit_b, cal_b = set(perm[: int(0.9 * nb)].tolist()), set(perm[int(0.9 * nb):].tolist())
    pos_idx = np.nonzero(train["label"] == 1)[0]
    in_fit = np.array([int(train["b"][i]) in fit_b for i in pos_idx])
    fit_idx = rng.choice(pos_idx[in_fit], N_FIT, replace=False)
    cal_idx = rng.choice(pos_idx[~in_fit], N_CALIB, replace=False)
    occ, fc = real_states(train, fit_idx)
    cocc, cfc = real_states(train, cal_idx)
    model = Novelty().to(dev)
    with torch.no_grad():
        t = model.target(model.features(torch.from_numpy(occ[:5000]).to(dev), torch.from_numpy(fc[:5000]).to(dev)))
        model.t_mean.copy_(t.mean(0))
        model.t_std.copy_(t.std(0) + 1e-6)
    opt = torch.optim.Adam(model.predictor.parameters(), lr=1e-3)
    occ_t, fc_t = torch.from_numpy(occ).to(dev), torch.from_numpy(fc).to(dev)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(occ_t), device=dev)
        run = []
        for s in range(0, len(order), 256):
            i = order[s:s + 256]
            loss = model.err(occ_t[i], fc_t[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run.append(loss.item())
        if epoch % 5 == 4 or epoch == 0:
            print(f"novelty epoch {epoch} fit loss {np.mean(run):.4f}", flush=True)
    cal = errors(model, cocc, cfc)
    consts.update(mu=float(cal.mean()), sd=float(cal.std()))

    # detector check: real eval states vs states along the existing generated buildings
    ev_pos = np.nonzero(ev["label"] == 1)[0]
    eocc, efc = real_states(ev, rng.choice(ev_pos, N_CHECK, replace=False))
    real_err = errors(model, eocc, efc)
    check = {"real_eval_mean_err": float(real_err.mean()), "calibration_mean_err": consts["mu"]}
    for n in (1, 64, 512):
        gocc, gfc = generated_states(Path(a.gen) / f"gen_N{n}.pkl", ev["fp"], N_CHECK // 300, rng)
        g_err = errors(model, gocc, gfc)
        y = np.r_[np.zeros(len(real_err)), np.ones(len(g_err))]
        check[f"N{n}"] = dict(auc_real_vs_generated=float(roc_auc_score(y, np.r_[real_err, g_err])),
                              generated_mean_err=float(g_err.mean()), n_generated=len(g_err))
    check["gate_pass_N512_auc_ge_0.70"] = bool(check["N512"]["auc_real_vs_generated"] >= 0.70)
    torch.save(model.state_dict(), out / "novelty.pt")
    (out / "constants.json").write_text(json.dumps(consts, indent=1))
    (out / "detector_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(consts), flush=True)
    print(json.dumps(check, indent=1), flush=True)


if __name__ == "__main__":
    main()
