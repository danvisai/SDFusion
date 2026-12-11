# Building game (PROTOTYPE - throwaway, #194)

Open `game.html` in a browser (double-click; three.js is vendored in `vendor/`, no server, no network).
Rebuild after editing: replace `__FOOTPRINTS__` in `game.template.html` with `footprints.json` (see git log).
Rules self-test (no browser needed): `node selftest_node.mjs`. Open `game.html#demo` to see a pre-built state (screenshot: `screenshot_demo.png`, taken with headless Firefox: `firefox --headless --screenshot out.png --window-size 1440,900 file://.../game.html#demo`).
`footprints.json`: 8 real footprints from `real.h5` (mid-size per group) with the real building's height for reference.

## Footprint orientation (finding, 2026-09-26)

Corpus footprints are NOT orientation-normalised. On 450 sampled rows (30 per group, 15 groups): only 30.7% have their best-fit rectangle within 6 degrees of the grid axes, 50.2% are 20 degrees or more off-axis. The axis-aligned bounding box is filled 0.57 (median) but the best-fit rotated rectangle is filled 0.89. Axis-aligned blocks therefore fit about half the buildings badly. The game lists 8 axis-aligned footprints, and 4 diagonal buildings each with a "straightened" twin (rotated to their best-fit axes, bilinear resample, threshold 0.5, 3x3 close and open). Keys: T top view, V straight-on view.

## Grid alignment (2026-09-26)

The block grid is no longer anchored to the 64x64 canvas corner. `bestOffset()` tries all 16x16 grid offsets per footprint and picks the one where aligned 16, 8 then 4 blocks fully inside the footprint cover the most area (offsets nest, so 16/8/4 stay a consistent hierarchy). The straightened example footprints reach 89% to 91% ground coverage with 16/8/4 blocks. Grid lines and a green tint for legal positions of the current size are drawn over the footprint. 2- and 1-blocks are hand-placeable (keys 4, 5) because footprint cells outside every aligned block cannot be reached by Split.

Corpus measurement (150 buildings, 3D blocks, grid anchored to ground and to the footprint's min corner instead of the canvas corner, `prototype_piece_hierarchy.py --anchor-xz`): blocks >= 16 cover 10.1% of a median building (was 3.4%); blocks >= 4 cover 74.0% with 228 pieces (was 73.5% with 220). Anchoring barely moves the aggregate; most of what is left is irregular edges and rotated buildings. The best-offset search used in the game was not measured on the corpus.
