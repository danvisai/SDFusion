"""PROTOTYPE - THROWAWAY (#199). Correctness checks for prototype_datagen_pipeline.py, on real buildings.

Not a unit-test-on-fixtures suite: it samples real corpus rows and asserts invariants that only hold if
the generator is actually correct, mirroring how #193's decomposer and #194's game were verified.

Run:  ./venv/bin/python scripts/foundations/test_prototype_datagen_pipeline.py --n 12
"""
from __future__ import annotations

import argparse
import random

import h5py
import numpy as np

import prototype_datagen_pipeline as dg


def replay(order, pieces, shape=(64, 64, 64)):
    out = np.zeros(shape, bool)
    for pid in order:
        x, y, z, s = pieces[pid]
        out[x:x + s, y:y + s, z:z + s] = True
    return out


def check_building(occ, rng):
    pieces, owner = dg.octree_pieces(occ)
    enablers, ground = dg.support_enablers(pieces, owner)
    enabled_by = dg.reverse_adjacency(enablers, len(pieces))
    order, trigger = dg.random_legal_order(pieces, enablers, enabled_by, ground, rng)

    out = {}
    out["all_pieces_placed"] = len(order) == len(pieces) and len(set(order)) == len(pieces)

    # exact replay: the octree'd (ground+footprint-corner anchored, rolled) occupancy, not necessarily
    # byte-identical to the input array's coordinates -- rebuild the same rolled occupancy to compare.
    ys = np.nonzero(occ.any(axis=(0, 2)))[0]
    y0 = int(ys[0]) if len(ys) else 0
    xs_all = np.nonzero(occ.any(axis=(1, 2)))[0]
    zs_all = np.nonzero(occ.any(axis=(0, 1)))[0]
    x0 = int(xs_all[0]) if len(xs_all) else 0
    z0 = int(zs_all[0]) if len(zs_all) else 0
    rolled = np.roll(occ, (-x0, -y0, -z0), axis=(0, 1, 2))
    out["exact_replay"] = bool((replay(order, pieces) == rolled).all())

    # every step is legal given only the pieces placed strictly before it (ground, or a placed enabler)
    placed = set()
    legal_order = True
    for pid in order:
        if not (ground[pid] or (enablers[pid] & placed)):
            legal_order = False
            break
        placed.add(pid)
    out["order_is_legal"] = legal_order

    # drop_support negatives: the reported orphan set is genuinely unreachable from the ground within
    # the corrupted remaining set, and reachable BEFORE the drop (sanity: the drop really broke it)
    drop_ok = True
    found_any = False
    for _ in range(5):
        k = rng.randrange(max(2, len(order) // 20), len(order))
        c = dg.corrupt_drop_support(order[:k], enabled_by, ground, rng)
        if c is None:
            continue
        found_any = True
        remaining = set(c["remaining"])
        full_prefix = set(order[:k])
        r_before = dg.reach(full_prefix, enabled_by, ground)
        r_after = dg.reach(remaining, enabled_by, ground)
        if r_before != full_prefix:  # the real prefix must itself be fully realizable
            drop_ok = False
        if r_after == remaining:  # dropping the piece must actually break something
            drop_ok = False
        if not set(c["orphaned"]).issubset(remaining - r_after):
            drop_ok = False
    out["drop_support_found"] = found_any
    out["drop_support_valid"] = drop_ok

    # scatter negatives: genuinely illegal against the real footprint/owner state used to construct them
    footprint = occ.any(axis=1)  # NB: unrolled footprint; scatter is checked in its own (ground_owner) frame
    scatter_ok = True
    ground_owner = np.full((64, 64, 64), -1, np.int32)
    for pid in [i for i in range(len(pieces)) if ground[i]]:
        x, y, z, s = pieces[pid]
        ground_owner[x:x + s, y:y + s, z:z + s] = pid
    rolled_fp = rolled.any(axis=1)
    for c in dg.corrupt_scatter(rolled_fp, ground_owner, rng):
        ok, why = dg.legality(None, rolled_fp, ground_owner, c["x"], c["y"], c["z"], c["s"])
        if ok:
            scatter_ok = False
    out["scatter_valid"] = scatter_ok

    return out, len(pieces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    h = h5py.File(dg.REAL, "r")
    key = np.char.decode(h["source_key"][:], "utf-8")
    sid = h["source_id"][:]
    group = np.where(key == "", np.char.add("legacy", sid.astype(str)), key)
    names, counts = np.unique(group, return_counts=True)
    names = names[counts >= 2000]
    npy_rng = np.random.default_rng(a.seed)
    rows = sorted(int(r) for g in names[:a.n] for r in npy_rng.choice(np.nonzero(group == g)[0], 1, replace=False))

    rng = random.Random(a.seed)
    agg = {}
    for r in rows:
        occ = np.asarray(h["sdf"][r]) <= 0
        out, npieces = check_building(occ, rng)
        for k, v in out.items():
            agg.setdefault(k, []).append(v)
        print(r, npieces, out)

    print("\nSUMMARY over", len(rows), "buildings")
    bad = 0
    for k, vs in agg.items():
        if k == "drop_support_found":
            rate = sum(vs) / len(vs)
            print(f"  {k}: {sum(vs)}/{len(vs)} buildings produced at least one drop_support negative ({rate:.0%})")
            continue
        ok = all(vs)
        print(("PASS " if ok else "FAIL ") + k)
        if not ok:
            bad += 1
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
