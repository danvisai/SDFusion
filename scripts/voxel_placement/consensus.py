"""Consensus network (#186). Pre-registration: docs/wayfinding/voxel-placement/consensus-preregistration.md

Shared pieces: the three teachers, the footprint split, candidate pools, the product-of-experts consensus, the
weight merges, and the recorded teacher-to-teacher KL matrix.

Run: ./venv/bin/python scripts/voxel_placement/consensus.py split    --data <dir> --root <vp_data> --out <dir>
     ./venv/bin/python scripts/voxel_placement/consensus.py kl-matrix --data <dir> --root <vp_data> --out <dir>
     ./venv/bin/python scripts/voxel_placement/consensus.py merge    --root <vp_data> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.voxel_placement import policy as P  # noqa: E402
from scripts.voxel_placement import validator as V  # noqa: E402
from scripts.voxel_placement.generate import pick_footprints  # noqa: E402

POOL = 64                                   # candidate blocks per state, teachers and students alike
TEACHERS = ("P1", "RL", "V")
STATES_PER_BUILDING = 8
DEV_N, DEV_SEED = 100, 3
NEG_INF = -1e9


def paths(root):
    root = Path(root)
    return dict(P1=root / "policy/model.pt", RLA=root / "rl/A/model.pt", RLB=root / "rl/B/model.pt", V=root / "runs/A/model.pt",
                consts=root / "novelty/constants.json")


def load_model(path, dev="cuda"):
    m = V.Validator().to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    return m.eval()


class Teachers:
    """P1, RL (mean of the RL-A and RL-B logits) and V (validator logit, z-scored), each as logits over a pool."""

    def __init__(self, root, which=TEACHERS, dev="cuda"):
        p = paths(root)
        self.which = tuple(which)
        self.models = {}
        if "P1" in self.which:
            self.models["P1"] = [load_model(p["P1"], dev)]
        if "RL" in self.which:
            self.models["RL"] = [load_model(p["RLA"], dev), load_model(p["RLB"], dev)]
        if "V" in self.which:
            self.models["V"] = [load_model(p["V"], dev)]
        c = json.loads(p["consts"].read_text())
        self.z_mean, self.z_sd = c["z_mean"], c["z_sd"]

    @torch.no_grad()
    def logits(self, fp, prefix, pad, cands):
        out = {}
        for name, ms in self.models.items():
            z = torch.stack([P.logits(m, fp, prefix, pad, cands) for m in ms]).mean(0)
            out[name] = (z - self.z_mean) / self.z_sd if name == "V" else z
        return out


def make_pool(legal, rng, size=POOL):
    """(blocks [size, 4] float32, mask [size] bool): up to `size` legal blocks sampled uniformly, padded by repeating block 0."""
    n = len(legal)
    take = rng.choice(n, min(size, n), replace=False)
    cands = np.zeros((size, 4), np.float32)
    mask = np.zeros(size, bool)
    cands[:len(take)] = legal[take]
    cands[len(take):] = legal[take[0]]
    mask[:len(take)] = True
    return cands, mask


def masked_logp(z, mask):
    """log-softmax of logits z [E, C] over the True entries of mask."""
    return torch.log_softmax(z.masked_fill(~mask, NEG_INF), dim=-1)


def consensus_logp(logps, w, mask):
    """Product of experts: log c = log-softmax of sum_i w_i log q_i, over the pool."""
    s = sum(float(wi) * logps[name] for name, wi in zip(TEACHERS, w) if wi)
    return masked_logp(s, mask)


def kl(logp, logq, mask):
    """Per-state KL(p || q) in nats over the masked pool. logp, logq: [E, C]."""
    return (logp.exp() * (logp - logq)).masked_fill(~mask, 0.0).sum(-1)


def split_files(ev, root):
    """dev: 100 of the 300 generator-test footprints (seed 3). test: the rest minus the footprints already shown in the
    two whole-building audits."""
    chosen = [int(b) for b in pick_footprints(ev)]
    dev = sorted(int(b) for b in np.random.default_rng(DEV_SEED).choice(chosen, DEV_N, replace=False))
    used = set()
    for name in ("wb_key.json", "rl_key.json"):
        used |= {k["building"] for k in json.loads((Path(root) / "audit" / name).read_text())}
    test = [b for b in chosen if b not in set(dev) and b not in used]
    return dict(dev=dev, test=test, used_in_audits=sorted(used), n_chosen=len(chosen))


def state_at(d, b, k):
    """(building, prefix pieces, legal blocks) before the k-th real piece of building b, or None with fewer than 2 legal blocks."""
    pcs, legal = P.state(d, b, k)
    return (b, pcs[-V.MAX_PREFIX:], legal) if len(legal) >= 2 else None


def real_states(ev, buildings, per_building, rng):
    """Items (building, prefix pieces, legal blocks) at random positions of the real build sequences."""
    items = []
    for b in buildings:
        n = int(ev["offs"][b + 1] - ev["offs"][b])
        if n < 1:
            continue
        items += [it for k in rng.choice(n, min(per_building, n), replace=False) if (it := state_at(ev, b, int(k)))]
    return items


def batch_tensors(ev, items, rng, dev="cuda"):
    """items -> (fp, prefix, pad, cands, mask) on the device."""
    pools = [make_pool(legal, rng) for _, _, legal in items]
    fp, prefix, pad, _ = P.collate([(ev["fp"][b], p, pools[i][0][:1]) for i, (b, p, _) in enumerate(items)])
    cands = torch.from_numpy(np.stack([c for c, _ in pools]))
    mask = torch.from_numpy(np.stack([m for _, m in pools]))
    return tuple(t.to(dev) for t in (fp, prefix, pad, cands, mask))


def kl_matrix(root, data, out, batch=16):
    ev = dict(np.load(Path(data) / "eval.npz"))
    sp = split_files(ev, root)
    rng = np.random.default_rng(0)
    items = real_states(ev, sp["dev"], STATES_PER_BUILDING, rng)
    teachers = Teachers(root)
    names = list(TEACHERS)
    sums = {(i, j): [] for i in names for j in names}
    ent = {n: [] for n in names}
    for s in range(0, len(items), batch):
        fp, prefix, pad, cands, mask = batch_tensors(ev, items[s:s + batch], rng)
        lp = {k: masked_logp(z, mask) for k, z in teachers.logits(fp, prefix, pad, cands).items()}
        for i in names:
            ent[i] += (-(lp[i].exp() * lp[i]).masked_fill(~mask, 0).sum(-1)).tolist()
            for j in names:
                sums[(i, j)] += kl(lp[i], lp[j], mask).tolist()
    res = dict(n_states=len(items), n_dev_buildings=len(sp["dev"]), pool=POOL, states_per_building=STATES_PER_BUILDING,
               mean_pool_size=float(np.mean([min(POOL, len(l)) for _, _, l in items])),
               kl={f"{i}||{j}": float(np.mean(v)) for (i, j), v in sums.items()},
               entropy={k: float(np.mean(v)) for k, v in ent.items()}, max_entropy=float(np.mean([np.log(min(POOL, len(l))) for _, _, l in items])))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "teacher_kl.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def average(state_dicts, weights):
    return {k: sum(w * sd[k].float() for w, sd in zip(weights, state_dicts)) for k in state_dicts[0]}


def merge(root, out):
    p = paths(root)
    sd = {k: torch.load(p[k], map_location="cpu") for k in ("P1", "RLA", "RLB", "V")}
    rl_mean = average([sd["RLA"], sd["RLB"]], [0.5, 0.5])
    arms = {"M1": average([sd["P1"], sd["RLA"], sd["RLB"]], [1 / 3] * 3),
            "M1b": average([sd["P1"], rl_mean], [0.5, 0.5]),
            "M2": average([sd["P1"], sd["RLA"], sd["RLB"], sd["V"]], [0.25] * 4)}
    for name, w in arms.items():
        d = Path(out) / name
        d.mkdir(parents=True, exist_ok=True)
        torch.save(w, d / "model.pt")
        print("wrote", d / "model.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["split", "kl-matrix", "merge"])
    ap.add_argument("--data")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "split":
        sp = split_files(dict(np.load(Path(a.data) / "eval.npz")), a.root)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "split.json").write_text(json.dumps(sp, indent=1))
        print({k: (len(v) if isinstance(v, list) else v) for k, v in sp.items()})
    elif a.mode == "kl-matrix":
        kl_matrix(a.root, a.data, a.out)
    else:
        merge(a.root, a.out)
