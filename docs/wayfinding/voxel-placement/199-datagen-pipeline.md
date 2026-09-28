# #199 - The automatic label-generation pipeline

Throwaway prototype: `scripts/foundations/prototype_datagen_pipeline.py` (branch `prototype/datagen-pipeline`).
Correctness checks: `scripts/foundations/test_prototype_datagen_pipeline.py`.
Sample output (195 buildings): `199_sample_rows.parquet`.

## Design, and what it is built on

- **Positives.** One random legal build order per building over the aligned power-of-two 3D block
  octree (#193/#194's rules: ground, or on a placed block, or beside one). The support rule is an
  OR-frontier (any one qualifying neighbour is enough), not an AND-dependency DAG, so #197's
  Kahn's-plus-random-choice finding (cirq, Meta's iGSM) does not apply directly; the sampler here is a
  random frontier walk instead - pop a uniformly random legal piece each step, using a reverse-adjacency
  index so each step is O(its own edges), not O(remaining pieces). Every prefix of the order is a
  positive partial state.
- **Negatives, generated online (SQIL's mechanism, per #198), not pre-baked:**
  - `drop_support`: remove one piece from a real prefix and recheck ground-reachability through the
    remaining pieces only (reuses the `reach()` check #193's corpus-scale replay validated). If some
    piece becomes unreachable, the remaining set is a genuine "not a building" state - a floating piece
    with no real support.
  - `scatter_outside` / `scatter_floating`: attempt a block outside the true footprint, or touching
    nothing placed. Checked against the real legality rule and asserted illegal - true hard-rule
    rejections, what the game's `legality()` rejects silently.
- **Storage.** Piece-placement delta rows (building_id, sample_id, step_idx, kind, size, x, y, z, label)
  in Parquet, per #198's finding that dense per-step occupancy does not scale. Full-occupancy Zarr
  checkpoints (#198's other recommendation) are NOT implemented - out of scope for this throwaway.
- **Orientation.** `--straighten` rotates each building to its footprint's best-fit axes before
  decomposition (as in #194); without it, buildings decompose as stored. Canonical choice is still open
  in the map's fog.

## Correctness (test_prototype_datagen_pipeline.py, 12 real buildings, one seed)

| check | result |
|---|---|
| every octree piece gets placed exactly once | PASS (12/12) |
| the placed pieces replay to the exact source occupancy | PASS (12/12) |
| every step is legal given only the strictly-earlier prefix | PASS (12/12) |
| `drop_support` negatives are genuinely broken (orphaned piece unreachable only after the drop) | PASS (12/12 that produced one) |
| `scatter_*` negatives are genuinely illegal against the real rule | PASS (12/12) |
| at least one `drop_support` negative was found | 10/12 buildings (83%; a 3-try budget does not always find one) |

## Throughput and scale (195 buildings, single core, one random order + up to 5 corruption attempts each)

- **3.59 buildings/s/core** (54.3s for 195 buildings), about 3.6x #193's decomposer (~1/s), because this
  generator does not run the exhaustive multi-size replay/support check - it builds one octree, one
  random order, and a handful of corruption attempts.
- **995k rows, 2.61 MB** (Parquet, zstd) for 195 buildings -> **~20.9 GB for the full 1.56M-row corpus**,
  matching #198's low-end delta-row estimate (26 GB to 1.5 TB depending on piece vocabulary) almost
  exactly, since this uses the same "rows, not grids" design the storage research recommended.
- **Full corpus, one random order per building: ~121 hours on one core.** Parallelises embarrassingly
  (one process per building, the only pattern #197 found in use anywhere for this workload) - about 4
  hours on 30 cores.
- `--straighten` runs at the same throughput (3.68 buildings/s/core on a 30-building check) with no
  correctness regression observed.

## Known gap (not a new bug - quantifies #193/#194's already-documented finding)

Across the 195-building throughput run, 996,028 octree pieces existed but only 994,349 "place" rows were
written (99.83% piece coverage) - some real buildings contain a mass reachable only from above, which the
support rule genuinely cannot place, matching #193's corpus-scale replay finding (96.7% of buildings
fully replayable at all block sizes) and #194's owner-facing note about the same rule. Not re-derived here
at voxel-volume granularity; #193's per-building breakdown (a handful of small losses, one larger one)
is the existing reference.

## Limits

Single seed for the throughput run; one random order per building (multiple orders/building, negative
diversity beyond drop_support/scatter, and full-occupancy Zarr checkpoints are left for a future
iteration if the model-training decisions ahead need them); `--straighten` checked for throughput and
crash-freedom only, not re-verified for exact-replay correctness (the underlying rotation is the same
code path already checked in #194).
