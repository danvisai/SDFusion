"""Build the validator pilot's examples (#186; design #201, pre-registration in
docs/wayfinding/voxel-placement/validator-pilot-preregistration.md).

Pass 1 turns each sampled building into (footprint, random legal coarse build order). Pass 2 turns each
into prefix examples: one positive (prefix + the building's true next piece) and swap negatives (prefix + a
piece a different building placed at the same progress fraction, kept only if it is legal here).

Run: ./venv/bin/python scripts/voxel_placement/build_dataset.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.voxel_placement import geometry as G  # noqa: E402

DATA = Path("/scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion/data/real_massing_v1")
PREFIXES_PER_BUILDING = 16
MIN_GROUP_ROWS = 2000
DONOR_ATTEMPTS = 200


def group_labels(h) -> np.ndarray:
    key = np.char.decode(h["source_key"][:], "utf-8")
    sid = h["source_id"][:]
    return np.where(key == "", np.char.add("legacy", sid.astype(str)), key)


def sample_rows_v2(held_out: int, seed: int, bw_cap: int, legacy_cap: int = 0):
    """Scale-up sampling (docs/wayfinding/voxel-placement/scale-preregistration.md): every row of the original
    sources ("legacy*": NL, DE, JP), plus up to `bw_cap` rows per BuildingWorld city with >= MIN_GROUP_ROWS rows.
    `legacy_cap` > 0 caps the original sources too (smoke runs only)."""
    with h5py.File(DATA / "corpus_ledger.h5", "r") as led, h5py.File(DATA / "real.h5", "r") as h:
        ledger_rows, flag = led["row"][:], led["held_out"][:]
        group = group_labels(h)
    pool = ledger_rows[flag == held_out]
    names, counts = np.unique(group[pool], return_counts=True)
    rng = np.random.default_rng(seed)
    rows = []
    for g, c in zip(names, counts):
        legacy = g.startswith("legacy")
        if not legacy and c < MIN_GROUP_ROWS:
            continue
        cap = legacy_cap if legacy else bw_cap
        members = pool[group[pool] == g]
        rows.append(np.sort(rng.choice(members, min(cap, c), replace=False)) if cap else members)
    rows = np.sort(np.concatenate(rows))
    return rows, group[rows], [str(g) for g in np.unique(group[rows])]


def sample_rows(n: int, held_out: int, seed: int):
    """n rows with the given held_out flag, equal share per group of >= MIN_GROUP_ROWS rows (ledger rows only)."""
    with h5py.File(DATA / "corpus_ledger.h5", "r") as led, h5py.File(DATA / "real.h5", "r") as h:
        ledger_rows, flag = led["row"][:], led["held_out"][:]
        group = group_labels(h)
    pool = ledger_rows[flag == held_out]
    names, counts = np.unique(group[pool], return_counts=True)
    keep = counts >= MIN_GROUP_ROWS if held_out == 0 else counts >= 1
    names, counts = names[keep], counts[keep]
    while True:                    # equal share per group; drop groups too small to supply it
        per = max(1, n // len(names))
        small = counts < per
        if not small.any():
            break
        names, counts = names[~small], counts[~small]
    rng = np.random.default_rng(seed)
    rows = np.sort(np.concatenate([rng.choice(pool[group[pool] == g], per, replace=False) for g in names]))
    return rows, group[rows], list(names)


_H = None


def _building(row: int):
    global _H
    if _H is None:
        _H = h5py.File(DATA / "real.h5", "r")
    return G.anchor(np.asarray(_H["sdf"][row]) <= 0)


def pass1(args):
    row, seed = args
    occ = _building(row)
    pieces = G.octree_pieces(occ)
    order = G.random_legal_order(pieces, random.Random(seed))
    return (row, occ.any(axis=1), np.array([pieces[i] for i in order], np.int16).reshape(-1, 4),
            len(pieces) - len(order))


_POOL = {}


def pass2(a):
    """Examples for building index `a` against the donor pool in _POOL."""
    fps, pcs, offs, n_swaps, seed = _POOL["fp"], _POOL["pcs"], _POOL["offs"], _POOL["n_swaps"], _POOL["seed"]
    rng = random.Random(seed * 1_000_003 + a)
    mine = pcs[offs[a]:offs[a + 1]]
    n_b = len(offs) - 1
    out, skipped = [], 0
    if len(mine) < 2:
        return out, PREFIXES_PER_BUILDING
    fracs = sorted(rng.uniform(0.05, 0.95) for _ in range(PREFIXES_PER_BUILDING))
    occ, placed = np.zeros((G.N,) * 3, bool), 0
    for f in fracs:
        k = min(int(f * len(mine)), len(mine) - 1)
        for p in mine[placed:k]:
            x, y, z, s = map(int, p)
            occ[x:x + s, y:y + s, z:z + s] = True
        placed = k
        truth = tuple(int(v) for v in mine[k])
        seen, swaps = {truth}, []
        for _ in range(DONOR_ATTEMPTS):
            b = rng.randrange(n_b)
            if b == a:
                continue
            donor = pcs[offs[b]:offs[b + 1]]
            if len(donor) == 0:
                continue
            cand = tuple(int(v) for v in donor[min(int(f * len(donor)), len(donor) - 1)])
            if cand in seen or not G.legal(fps[a], occ, cand)[0]:
                continue
            seen.add(cand)
            swaps.append(cand)
            if len(swaps) == n_swaps:
                break
        if not swaps:
            skipped += 1
            continue
        pid = (a << 8) | len(out)
        out.append((a, k, truth, 1, pid))
        out.extend((a, k, c, 0, pid) for c in swaps)
    return out, skipped


def build_split(name, n, held_out, seed, n_swaps, workers, out_dir, v2=None):
    t0 = time.time()
    rows, grp, names = sample_rows_v2(held_out, seed, *v2) if v2 else sample_rows(n, held_out, seed)
    gid = np.array([names.index(g) for g in grp], np.int16)
    with Pool(workers) as p:
        res = p.map(pass1, [(int(r), seed * 7919 + int(r)) for r in rows], chunksize=8)
    fps = np.stack([r[1] for r in res]).astype(bool)
    pcs_list = [r[2] for r in res]
    offs = np.concatenate([[0], np.cumsum([len(x) for x in pcs_list])]).astype(np.int64)
    pcs = np.concatenate(pcs_list)
    unplaced = sum(r[3] for r in res) / max(1, sum(r[3] for r in res) + len(pcs))
    print(f"[{name}] pass1 {len(rows)} buildings {time.time() - t0:.0f}s, "
          f"{len(pcs)} coarse pieces placed, {unplaced:.3%} unreachable", flush=True)

    _POOL.update(fp=fps, pcs=pcs, offs=offs, n_swaps=n_swaps, seed=seed)
    with Pool(workers) as p:  # forked after _POOL is filled, so the donor pool is shared copy-on-write
        res2 = p.map(pass2, range(len(rows)), chunksize=16)
    ex = [e for r, _ in res2 for e in r]
    skipped = sum(s for _, s in res2)
    total_prefixes = len(rows) * PREFIXES_PER_BUILDING
    arr = dict(
        b=np.array([e[0] for e in ex], np.int32), k=np.array([e[1] for e in ex], np.int32),
        cand=np.array([e[2] for e in ex], np.int16), label=np.array([e[3] for e in ex], np.int8),
        pid=np.array([e[4] for e in ex], np.int64),
        fp=fps, pcs=pcs, offs=offs, row=rows.astype(np.int64), group=gid)
    np.savez_compressed(out_dir / f"{name}.npz", **arr)
    meta = dict(split=name, buildings=len(rows), prefixes=total_prefixes, prefixes_skipped=skipped,
                skip_share=skipped / total_prefixes, examples=len(ex), positives=int((arr["label"] == 1).sum()),
                unreachable_piece_share=unplaced, groups=names, seconds=time.time() - t0)
    print(json.dumps(meta), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--n-eval", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--splits", default="train,eval")
    ap.add_argument("--scheme", choices=["equal", "v2"], default="equal", help="v2: all original rows + capped BuildingWorld (train split only)")
    ap.add_argument("--bw-cap", type=int, default=20000, help="v2: rows per BuildingWorld city")
    ap.add_argument("--legacy-cap", type=int, default=0, help="v2 smoke runs only: cap the original sources")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metas = {}
    if "train" in a.splits:
        v2 = (a.bw_cap, a.legacy_cap) if a.scheme == "v2" else None
        metas["train"] = build_split("train", a.n_train, 0, a.seed, 1, a.workers, out, v2)
    if "eval" in a.splits:
        metas["eval"] = build_split("eval", a.n_eval, 1, a.seed + 1, 7, a.workers, out)
    tr_rows, ev_rows = np.load(out / "train.npz")["row"], np.load(out / "eval.npz")["row"]
    assert not set(tr_rows.tolist()) & set(ev_rows.tolist()), "train and eval buildings overlap"
    (out / "meta.json").write_text(json.dumps(metas, indent=1))


if __name__ == "__main__":
    main()
