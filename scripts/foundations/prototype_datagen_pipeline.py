"""PROTOTYPE - THROWAWAY (#199). Automatic label-generation pipeline: real.h5 -> labeled training rows,
no human in the loop.

Builds on: #193 (piece decomposition), #191/#194 (game rules: aligned power-of-two 3D blocks, ground at
the lowest occupied layer, a block is legal if it sits on the ground, on a placed block below, or beside
a placed block), and the open-source/storage prior art (#197, #198).

Positives: for each building, ONE random legal build order over its aligned block decomposition. #197
found no open-source project samples multiple random orders from one static structure (every comparable
project hard-codes a single canonical order or replays one recorded human log); the closest real pattern
is cirq's / Meta iGSM's Kahn's-algorithm-plus-random-choice topological sampler, but that solves an
AND-dependency DAG. Our support rule is an OR-frontier (a block becomes legal as soon as ANY ONE
qualifying neighbour is placed), so the sampler here is a random frontier walk, not a DAG toposort:
maintain the legal frontier as a set and pop a uniformly random member each step. Every prefix of the
resulting order is a labelled-positive partial state.

Negatives, generated online alongside the positives (SQIL's mechanism per #198: expert states get label
1, self-generated states get label 0 -- no static negatives corpus is pre-built):
  - drop_support: remove one piece from a real prefix and re-check reachability from the ground through
    the REMAINING pieces only (reuses the reach() check #193's support-rule replay validated). If some
    piece becomes unreachable, the remaining set is a genuine "not a building" partial state (a floating
    piece with no real support).
  - scatter_outside: attempt to add a block outside the true footprint.
  - scatter_floating: attempt to add a block touching nothing already placed.
  Both scatter kinds are checked against the real legality rule and asserted illegal, so they are true
  hard-rule rejections, exactly what the game's legality() rejects silently.

Storage: piece-placement delta ROWS (building_id, sample_id, step_idx, kind, size, x, y, z, label), per
#198's finding that dense per-step occupancy does not scale (107 TB to 2.4 PB for the full corpus).
Written as Parquet. Full-occupancy checkpoints (Zarr v3 with sharding, per #198) are NOT implemented
here -- flagged as follow-up, out of scope for this throwaway measurement.

Orientation: --straighten rotates each building to its footprint's best-fit axes before decomposition
(the same fix used in the game, #194); without it, buildings are decomposed as stored. Which is canonical
is still open in the map's fog.

Run:  ./venv/bin/python scripts/foundations/prototype_datagen_pipeline.py --n 200 --out <dir>
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import ndimage

REAL = "/scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion/data/real_massing_v1/real.h5"
N = 64
SIZES = [32, 16, 8, 4, 2, 1]


# ---- geometry: octree decomposition + support graph (validated in #193's corpus-scale replay) --------
def straighten(occ: np.ndarray) -> np.ndarray:
    """Rotate the building (all Y layers together) to its footprint's best-fit rectangle axes."""
    fp = occ.any(axis=1)
    xs, zs = np.nonzero(fp)
    if len(xs) == 0:
        return occ
    best = (1e9, 0.0)
    P = np.stack([xs, zs], 1).astype(float)
    for a in np.arange(0, 90, 1.5):
        t = np.deg2rad(a)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        Q = P @ R.T
        area = (Q[:, 0].max() - Q[:, 0].min() + 1) * (Q[:, 1].max() - Q[:, 1].min() + 1)
        if area < best[0]:
            best = (area, a)
    a = best[1]
    cx, cz = xs.mean(), zs.mean()
    out = np.zeros_like(occ)
    best_fill, best_out = -1.0, occ
    for s in (-a, 90 - a):
        rotated = np.stack([ndimage.rotate(ndimage.shift(occ[:, y, :].astype(np.uint8), (31.5 - cx, 31.5 - cz), order=0),
                                            s, reshape=False, order=0) > 0 for y in range(occ.shape[1])], axis=1)
        fp2 = rotated.any(axis=1)
        if fp2.sum() == 0:
            continue
        xs2, zs2 = np.nonzero(fp2)
        fill = fp2.sum() / ((xs2.max() - xs2.min() + 1) * (zs2.max() - zs2.min() + 1))
        if fill > best_fill:
            best_fill, best_out = fill, rotated
    return best_out


def octree_pieces(occ: np.ndarray):
    """Ground- and footprint-corner-anchored octree decomposition (#193's validated anchoring). Returns
    pieces: list of (x, y, z, s) and owner: int32[N,N,N] piece index (-1 empty)."""
    ys = np.nonzero(occ.any(axis=(0, 2)))[0]
    y0 = int(ys[0]) if len(ys) else 0
    xs_all = np.nonzero(occ.any(axis=(1, 2)))[0]
    zs_all = np.nonzero(occ.any(axis=(0, 1)))[0]
    x0 = int(xs_all[0]) if len(xs_all) else 0
    z0 = int(zs_all[0]) if len(zs_all) else 0
    occ = np.roll(occ, (-x0, -y0, -z0), axis=(0, 1, 2))

    owner = np.full((N, N, N), -1, np.int32)
    pieces = []
    prev_full = np.array([[[occ.all()]]])
    for s in SIZES:
        n = N // s
        cnt = occ.reshape(n, s, n, s, n, s).sum(axis=(1, 3, 5))
        full = cnt == s ** 3
        parent_full = np.repeat(np.repeat(np.repeat(prev_full, 2, 0), 2, 1), 2, 2)
        placed = full & ~parent_full
        for bx, by, bz in np.argwhere(placed):
            pid = len(pieces)
            owner[bx * s:(bx + 1) * s, by * s:(by + 1) * s, bz * s:(bz + 1) * s] = pid
            pieces.append((int(bx * s), int(by * s), int(bz * s), s))
        prev_full = full
    return pieces, owner


def support_enablers(pieces, owner):
    """enablers[i] = set of piece ids that, if placed, make piece i legal (below-support OR lateral
    neighbour), plus a ground flag. Vectorised over the owner grid, mirroring #193's replay check."""
    n = len(pieces)
    ground = np.zeros(n, bool)
    y0 = min(p[1] for p in pieces) if pieces else 0
    for i, (_, y, _, _) in enumerate(pieces):
        if y == y0:
            ground[i] = True
    enablers = [set() for _ in range(n)]

    def add(a_idx, b_idx):
        m = (a_idx >= 0) & (b_idx >= 0) & (a_idx != b_idx)
        pairs = np.unique(np.stack([a_idx[m], b_idx[m]], 1), axis=0)
        for i, j in pairs:
            enablers[i].add(int(j))

    add(owner[:, 1:, :].ravel(), owner[:, :-1, :].ravel())              # i above j: j enables i
    ax, bx = owner[1:, :, :].ravel(), owner[:-1, :, :].ravel()
    add(ax, bx); add(bx, ax)                                            # lateral x, both directions
    az, bz = owner[:, :, 1:].ravel(), owner[:, :, :-1].ravel()
    add(az, bz); add(bz, az)                                            # lateral z, both directions
    return enablers, ground


def reverse_adjacency(enablers, n):
    """enabled_by[i] = pieces j such that i in enablers[j], i.e. placing i can make j legal. Turns every
    frontier walk below from O(pieces) per step into O(edges) total."""
    enabled_by = [[] for _ in range(n)]
    for j, es in enumerate(enablers):
        for i in es:
            enabled_by[i].append(j)
    return enabled_by


def reach(subset: set, enabled_by, ground) -> set:
    """Pieces in `subset` reachable from the ground using only edges within `subset` (BFS via the
    reverse-adjacency index, O(subset + internal edges)). A subset is a realizable ('is a building')
    partial state iff reach(subset) == subset."""
    frontier = [i for i in subset if ground[i]]
    seen = set(frontier)
    while frontier:
        i = frontier.pop()
        for j in enabled_by[i]:
            if j in subset and j not in seen:
                seen.add(j); frontier.append(j)
    return seen


def random_legal_order(pieces, enablers, enabled_by, ground, rng: random.Random):
    """Random frontier walk: pop a uniformly random legal piece each step, mark newly-enabled neighbours
    via the reverse-adjacency index (O(edges) total, not O(pieces) per step). Records, for each placed
    piece, one enabler already placed at the moment it became legal (its 'trigger'), used later to
    construct drop_support negatives."""
    n = len(pieces)
    legal = [i for i in range(n) if ground[i]]  # list doubling as a set-with-O(1)-random-pop (swap-remove)
    in_legal = set(legal)
    placed, order, trigger = set(), [], {}
    while legal:
        k = rng.randrange(len(legal))
        i = legal[k]
        legal[k] = legal[-1]; legal.pop()
        in_legal.discard(i)
        order.append(i)
        placed.add(i)
        already = enablers[i] & placed - {i}
        trigger[i] = next(iter(already), None)  # an already-placed enabler, or None (ground)
        for j in enabled_by[i]:
            if j not in placed and j not in in_legal:
                legal.append(j); in_legal.add(j)
    return order, trigger


# ---- negatives ------------------------------------------------------------------------------------
def corrupt_drop_support(prefix: list, enabled_by, ground, rng: random.Random, tries: int = 6):
    prefix_set = set(prefix)
    candidates = [p for p in prefix if not ground[p]]
    rng.shuffle(candidates)
    for p in candidates[:tries]:
        remaining = prefix_set - {p}
        r = reach(remaining, enabled_by, ground)
        if r != remaining:
            return {"dropped": p, "remaining": sorted(remaining), "orphaned": sorted(remaining - r)}
    return None


def legality(occ_shape, footprint: np.ndarray, owner: np.ndarray, x, y, z, s):
    if x < 0 or y < 0 or z < 0 or x + s > N or y + s > N or z + s > N:
        return False, "outside_grid"
    if not footprint[x:x + s, z:z + s].all():
        return False, "outside_footprint"
    if (owner[x:x + s, y:y + s, z:z + s] >= 0).any():
        return False, "overlap"
    if y == 0:
        return True, "ground"
    if (owner[x:x + s, y - 1, z:z + s] >= 0).any():
        return True, "below"
    for cy in range(y, y + s):
        for t in range(s):
            if x > 0 and owner[x - 1, cy, z + t] >= 0:
                return True, "lateral"
            if x + s < N and owner[x + s, cy, z + t] >= 0:
                return True, "lateral"
            if z > 0 and owner[x + t, cy, z - 1] >= 0:
                return True, "lateral"
            if z + s < N and owner[x + t, cy, z + s] >= 0:
                return True, "lateral"
    return False, "floating"


def corrupt_scatter(footprint: np.ndarray, owner: np.ndarray, rng: random.Random, tries: int = 8):
    out = []
    for _ in range(tries):
        s = rng.choice([4, 8])
        x, z = rng.randrange(0, N - s), rng.randrange(0, N - s)
        ok, why = legality(None, footprint, owner, x, 0, z, s)
        if not ok and why == "outside_footprint":
            out.append({"kind": "scatter_outside", "s": s, "x": x, "y": 0, "z": z, "reason": why})
            break
    ys = np.nonzero(owner.any(axis=(0, 2))[:] if False else (owner >= 0).any(axis=(0, 2)))[0]
    top = int(ys[-1]) + 1 if len(ys) else 0
    for _ in range(tries):
        s = rng.choice([4, 8])
        x, z = rng.randrange(0, N - s), rng.randrange(0, N - s)
        y = min(top + s, N - s)
        ok, why = legality(None, footprint, owner, x, y, z, s)
        if not ok and why == "floating":
            out.append({"kind": "scatter_floating", "s": s, "x": x, "y": y, "z": z, "reason": why})
            break
    return out


# ---- one building -> rows --------------------------------------------------------------------------
def process(occ: np.ndarray, building_id: int, sample_id: int, rng: random.Random):
    pieces, owner = octree_pieces(occ)
    enablers, ground = support_enablers(pieces, owner)
    enabled_by = reverse_adjacency(enablers, len(pieces))
    order, trigger = random_legal_order(pieces, enablers, enabled_by, ground, rng)
    footprint = occ.any(axis=1)

    rows = []
    for step, pid in enumerate(order):
        x, y, z, s = pieces[pid]
        rows.append(dict(building_id=building_id, sample_id=sample_id, step_idx=step, kind="place",
                          size=s, x=x, y=y, z=z, label=1))

    # negatives: a handful of drop_support corruptions at random prefix lengths
    for _ in range(3):
        k = rng.randrange(max(2, len(order) // 20), len(order))
        prefix = order[:k]
        c = corrupt_drop_support(prefix, enabled_by, ground, rng)
        if c is None:
            continue
        x, y, z, s = pieces[c["dropped"]]
        rows.append(dict(building_id=building_id, sample_id=sample_id, step_idx=k, kind="drop_support",
                          size=s, x=x, y=y, z=z, label=0))

    # negatives: hard-rule rejections against the ground-floor owner state (cheap, footprint/floating only)
    ground_owner = np.full((N, N, N), -1, np.int32)
    for pid in [i for i in range(len(pieces)) if ground[i]]:
        x, y, z, s = pieces[pid]
        ground_owner[x:x + s, y:y + s, z:z + s] = pid
    for c in corrupt_scatter(footprint, ground_owner, rng):
        rows.append(dict(building_id=building_id, sample_id=sample_id, step_idx=-1, kind=c["kind"],
                          size=c["s"], x=c["x"], y=c["y"], z=c["z"], label=0))

    return rows, len(pieces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--samples-per-building", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--straighten", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    h = h5py.File(REAL, "r")
    key = np.char.decode(h["source_key"][:], "utf-8")
    sid = h["source_id"][:]
    group = np.where(key == "", np.char.add("legacy", sid.astype(str)), key)
    names, counts = np.unique(group, return_counts=True)
    names = names[counts >= 2000]
    npy_rng = np.random.default_rng(a.seed)
    per = max(1, a.n // len(names))
    rows_list = sorted(int(r) for g in names for r in npy_rng.choice(np.nonzero(group == g)[0], per, replace=False))

    t0 = time.time()
    all_rows, n_pieces_total, n_neg = [], 0, 0
    for k, r in enumerate(rows_list):
        occ = np.asarray(h["sdf"][r]) <= 0
        if a.straighten:
            occ = straighten(occ)
        for s in range(a.samples_per_building):
            rows, npieces = process(occ, r, s, rng)
            all_rows.extend(rows)
            n_pieces_total += npieces
            n_neg += sum(1 for row in rows if row["label"] == 0)
        if k % 25 == 0:
            dt = time.time() - t0
            print(f"{k}/{len(rows_list)} buildings, {dt:.1f}s, {(k + 1) / max(dt, 1e-6):.2f} buildings/s", flush=True)

    dt = time.time() - t0
    table = pa.table({k: [row[k] for row in all_rows] for k in all_rows[0]})
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_dir / "rows.parquet", compression="zstd")

    n_buildings = len(rows_list)
    n_samples = n_buildings * a.samples_per_building
    print(f"done: {n_buildings} buildings, {n_samples} samples, {len(all_rows)} rows "
          f"({n_pieces_total} positive placements, {n_neg} negatives), {dt:.1f}s total, "
          f"{n_buildings / dt:.3f} buildings/s/core", flush=True)
    print(f"rows.parquet: {(out_dir / 'rows.parquet').stat().st_size / 1e6:.2f} MB", flush=True)

    full_corpus = 1_562_554
    est_hours = full_corpus / max(n_buildings / dt, 1e-9) / 3600
    est_size_gb = (out_dir / "rows.parquet").stat().st_size / 1e6 / n_buildings * full_corpus / 1000
    print(f"scaling estimate for the full corpus ({full_corpus} rows, {a.samples_per_building} sample(s)/building, "
          f"single core): ~{est_hours:.1f} hours, ~{est_size_gb:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
