# Research methods, one directory each

This directory is the map of every approach the Generative Towns project has tried, sorted so each
method can be read, verified and written up on its own. It exists to feed the full paper and the
project documentation: each method folder states the **approach, data inputs, algorithm, outputs,
and what went right (and wrong)**, and carries a `verify.sh` that re-runs its tests.

The 2-page poster (`../mig2026_poster.tex`) is the short form. It reports only Method 5's results
and mentions the others as history (its Phases A, B and C). Everything else here is the evidence
behind that history.

## Why the source code was not moved

The code is shared: `scene/sdf_edit.py`, `scripts/foundations/eval_massing_arms.py` and the data
loaders are imported by several methods, and 400+ tests pin those import paths. Moving files into
per-method folders would break the working system. So each method folder is a **container of
documentation, a manifest of code and evidence, and a verification script**, and the code stays
where it runs. The data is shared too (see `00-shared-data/`), as you asked: one copy, referenced
from every method.

## The methods

| Dir | Method | Role in the story | Verdict |
|---|---|---|---|
| [m1](m1-sdfusion-footprint-volume/) | SDFusion conditioned on a footprint volume | Phase A: does a model trained on real buildings help? | Worked: Chamfer 0.3313 to 0.1068 |
| [m2](m2-sdedit-transform/) | SDEdit transform (generate and edit with one operator) | Phase B: how should the prior be used? | Worked for massing, not for parts |
| [m3](m3-dense-grid-massing/) | Dense-grid solid massing and surface refinement | Phase B/C: the shipped volume generator | Gate passed, but near-identity and a roughness ceiling |
| [m4](m4-vecset-a2-latent-set/) | Latent-set (vecset) diffusion, "A2" | Phase C: the second route to the same ceiling | Negative: six negatives, then stopped |
| [m5](m5-height-map-program/) | **Height-map generator + typed carving program** | Phase C result, the poster's headline | **Positive: first generator that carves** |
| [m6](m6-retrieval-baselines/) | Extrusion, mean roof and 1-NN retrieval | The "no model" baselines in Table 1 | Baselines; 1-NN beaten on three axes |
| [m7](m7-detail-composition/) | Detail composed from real elements (C2) | Thesis claim C2 | Inactive; proof effort closed stale |
| [m8](m8-buildingworld-corpus/) | BuildingWorld corpus fold-in (1.5M buildings) | Scaling the data | Ingested; retrains KILLED / GUARD BROKEN |
| [m9](m9-whole-volume-voxel/) | Whole-volume voxel transform | Competing route beside m5 | Planning and prototype; gates settled |
| [m10](m10-voxel-placement/) | Voxel placement validator, learned judge, RL, datagen | Newest line: build-order generation | Validator passes its pilot; reward is exploitable |
| [m11](m11-town-pipeline/) | OSM tile to town, service, appearance | The end-to-end demo | Works; serves the arms of m3/m4/m5 |
| [00-shared-data](00-shared-data/) | Corpus, splits, held-out set, weights | Input to all of the above | |

Each folder holds `README.md` (the write-up), `verify.sh` (re-runs that method's tests) and
nothing else. Evidence stays at its source path, which each README links.

## Verify everything

```bash
bash docs/research/mig2026_poster/methods/run_all.sh        # all methods, summary table
bash docs/research/mig2026_poster/methods/m5-height-map-program/verify.sh   # one method
```

Latest recorded run: [VERIFICATION.md](VERIFICATION.md).

## Git map: which branch and PR holds which method

| Method | Where the work lives (all pushed, all merged into `main` unless noted) |
|---|---|
| m1, m2, m3, m4, m5, m6, m8, m9 | `massing-solid-gate-retrain`, merged via PRs #33, #83, #133, #137, #215 |
| m10 voxel placement | `voxel-placement-validator`, merged via PR #216 |
| m10 prior art (#189, #190, #195, #197, #198) | `research/*-prior-art`, merged via PRs #217 to #221 |
| m10 throwaway prototypes | `prototype/building-game`, `prototype/datagen-pipeline`, `prototype/piece-decomposition`: pushed, **deliberately not merged** (labelled throwaway) |
| m7 (C2 proof) and old demo | `cleanup/finalize-transform-composition-2026-07-10`, `upstream-training`: pushed, already ancestors of `main` |
| m9 whole-volume research | `research/whole-volume-voxel-state`, `research/whole-volume-voxel-reversibility`, `research/authentic-a2-voxel-supervision`, `fm/sdfusion-validity-contract-117`: remote-only, not merged |
| this reorganisation | `research/methods-containerization` |

The authoritative status index remains [`docs/PROJECT_STATE.md`](../../../PROJECT_STATE.md); read the
per-method README first, then follow its links.
