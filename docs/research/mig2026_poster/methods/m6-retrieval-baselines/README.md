# M6: no-model baselines (extrusion, corpus mean roof, 1-NN retrieval)

**Role.** These are the bars every model arm must clear. They carry no learned weights, so they
isolate what the model itself adds. They are the top block of the poster's Table 1.

## Approach
- *Footprint extrusion*: extrude the footprint to the stated height. The "do nothing" arm.
- *Corpus mean roof*: add the average roof carve of the training corpus to every footprint.
- *1-NN retrieval*: find the training building whose footprint is closest (footprint IoU) and return
  its height field. This is what "just look it up" scores.

## Data inputs
Held-out 714 (411 carve-needing) for scoring; the 34,909-building bank for retrieval and the mean
roof. See `../00-shared-data`.

## Algorithm
`methods/common/eval_massing_arms.py` builds the bank, retrieves, and scores every arm with
the same metrics: `missing` (ground truth cut away), `extra` (surplus left uncarved), degeneration
(missing >= 0.15), `vs_input`, and 3D IoU. `methods/footprint_diffusion/build_retrieval_index.py` and
`methods/footprint_diffusion/train_retrieval.py` build the index for the older demo.

## Outputs and results (n = 411 carve-needing)
| arm | missing | extra | degen. | 3D IoU |
|---|---|---|---|---|
| extrusion | 0.0000 | 0.2308 | 0.0000 | 0.8125 |
| corpus mean roof | 0.0135 | 0.1369 | 0.0000 | 0.8640 |
| 1-NN (34,909) | 0.0257 | 0.1031 | 0.1582 | 0.8355 |

## What went right
The scoring split (`missing` vs `extra`) is what exposed that earlier models were returning their
input. Retrieval is a strong baseline on `extra`, which is why beating it is the claim.

## What did not
1-NN fails on 15.8% of buildings (eats them): it supplies a different building's roof.

## Code and evidence
`methods/common/eval_massing_arms.py`, `docs/wayfinding/solid-first-subtractive-modeling/126-massing-scoring.md`, `127-height-map-generator.md`.
Run the tests with `./methods/run footprint_diffusion --test`.

## Verify
`./methods/run footprint_diffusion --test`
