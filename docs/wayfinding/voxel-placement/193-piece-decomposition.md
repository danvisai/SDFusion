# #193 - Can real buildings be decomposed into piece build sequences?

Throwaway prototype: `scripts/foundations/prototype_piece_decomposer.py` (branch `prototype/piece-decomposition`).
Raw per-building results: `193_decomposition_results.json`.

## Setup

- 300 rows from `real.h5`, 20 per group: 12 BuildingWorld cities (>= 2,000 rows) and the 3 legacy sources. Seed 0. Occupancy is `sdf <= 0`, 64^3, `[x, height, z]`.
- Game rules from the game-rules ticket: layer-locked bottom-up; a piece lies in one layer; it is legal if any cell has a filled cell below, or 4-touches an already placed cell of its layer. The lowest occupied layer is the ground.
- Three vocabularies, tiled greedily in raster order with a cube fallback (so tiling is always lossless): `cube`; `tetro` = cube + 19 planar tetromino orientations (priority O, I, L, T, S); `slab` = cube + tetrominoes + axis-aligned rectangles up to 16x16 (used when area >= 5).
- Canonical order: within a layer, lowest raster index among currently legal pieces.

## Results (n = 300)

| | cube | tetro | slab |
|---|---|---|---|
| exact replay under game rules | 98.3% | 98.3% | 98.3% |
| median pieces per building | 47,853 | 12,568 | 2,098 |
| p90 / max pieces | 85,597 / 151,661 | 22,394 / 38,162 | 4,677 / 7,168 |
| mean legal choices per step | 777 | 202 | 36 |
| steps with exactly one legal choice | 0.1% | 0.3% | 2.5% |

- **Lossless:** 295 of 300 replay exactly. The 5 failures (CapeTown 1, SanFrancisco 2, Yarra 2) each contain a layer-component with no filled cell below and no same-layer neighbour to hang from, i.e. a mass that is only reachable from above. This is a property of those buildings, not of the vocabulary: all three vocabularies fail on the same 5. 54 of 300 buildings have overhang cells (filled above empty), concentrated in SanFrancisco (19/20), Yarra (18/20), Tokyo (9/20); all of those except the 5 replay exactly, so the "supported by a neighbour" rule is doing real work.
- **Piece mix (tetro):** O 61.9%, I 30.7%, cube 5.2%, L 1.8%, T 0.3%, S 0.2%. **(slab):** slab 74.7%, cube 20.2%, rest under 5%. Caveat: greedy priority favours O then I, so L/T/S are under-used partly by construction. It shows they are not needed to tile these buildings, not that they are never useful.
- **Order ambiguity is huge.** Even with slabs there are ~36 legal choices per step on average and almost no forced steps. The "canonical" order (lowest raster index) is an arbitrary tie-break, so imitating it teaches an arbitrary order. Reversing the scan direction changes the piece count by a median 0.2% (tetro) and 1.7% (slab) and produces a different sequence.
- **Sequence length.** A median building is 47,853 voxels. Even tetrominoes need ~12.6k placements and slabs ~2.1k, far beyond hand-building in a game.

## Verdict

Decomposition is **feasible and lossless** for 98.3% of sampled buildings under the game's support rule. The vocabulary that matters is small: cube + 2x2 (O) + 1x4 (I, both orientations) + rectangles; L/T/S are not needed. But two facts constrain the game:

1. **A human cannot place 2k to 12k pieces per building at 64^3.** The playable game needs either much larger pieces (slabs), a coarser grid, or model-assisted play where the human judges rather than places.
2. **Demonstrations must not be treated as one fixed order.** With 36 to 777 legal choices per step, use random legal orders (or per-layer unordered sets) for imitation, not a single canonical sequence.

## Limits

n = 300, one seed, one greedy tiler (raster + priority order); no measurement of alternative tilings or of vertical (non-planar) pieces; the 5 non-replayable buildings were not inspected visually.

## Follow-up: coarse-to-fine splittable pieces (owner direction, 2026-09-25)

Prototype: `scripts/foundations/prototype_piece_hierarchy.py`, raw results `193_hierarchy_results.json`. n = 150 (10 per group), seed 0. Aligned power-of-two blocks (64 down to 1). A fully filled block whose parent is not fully filled is one placed piece; a partly filled block is a split. `quad` = squares inside each layer (layer-locked); `oct` = cubes in 3D (a piece may span layers).

| blocks of size >= | quad: median pieces / share of building covered | oct: median pieces / share covered |
|---|---|---|
| 16 | 28 / 19.7% | 0 / 0% |
| 8 | 282 / 54.5% | 30 / 39.2% |
| 4 | 951 / 78.5% | 221 / 69.3% |
| all sizes (full detail) | 5,452 (p90 9,560) | 5,972 (p90 9,584) |

- Full detail costs about 5.5k to 6k pieces: aligned blocks are worse than the free-position slab tiling above (2.1k median), because alignment forbids shifting a block to fit.
- The point of the hierarchy is the coarse pass: tens to a few hundred pieces cover 40% to 55% of a building's volume. The last ~10-20% is 1x1 and 2x2 cubes along boundaries (median share of volume in 1x1 cubes: 7% quad, 11% oct), which is thousands of pieces.
- Median split counts (mixed blocks to refine): quad 690 at size 8, oct 132 at size 8.

Limits: aligned grids only; no measurement of a non-aligned hierarchy; per-building variance is large (p90 pieces roughly 2x the median).

### Correction and support-rule replay (2026-09-25)

The hierarchy table above used a block grid anchored at absolute height 0. Buildings start at a higher layer, so no coarse block touched the ground. Re-run with the block grid **aligned to each building's ground layer** (`193_hierarchy_results.json` is now this version). Corrected 3D (`oct`) numbers, n = 150: blocks >= 8: median 30 pieces (p90 60) covering 45.5%; blocks >= 4: median 220 pieces (p90 391) covering 73.5%; all sizes median 4,877. The 2D `quad` table above is unchanged in substance.

Support-rule replay (`prototype_block_support_replay.py`, `193_block_support_results.json`), rule: a block is legal if it is on the ground, OR a bottom-face cell has a placed block directly below, OR it face-touches (4 lateral faces) a placed block:

| | fully replayable buildings | median pieces |
|---|---|---|
| all block sizes (32 to 1) | 145 / 150 (96.7%) | 4,877 |
| coarse blocks only (size >= 4, the hand-placed pass) | 143 / 150 (95.3%) | 220 |

- Failures with all sizes: 5 buildings; four lose only 1 to 388 voxels, one Montreal building loses 3,708 voxels (a mass reachable only from above).
- Failures in the coarse pass: 7 buildings (CapeTown x3, SanFrancisco x2, Calgary, Melbourne) where every coarse block is held up only by fine cells that do not exist yet in a coarse-only pass. One Montreal building has no coarse blocks at all. Mitigation for the game: interleave refinement or let the model's fill count as placed.
