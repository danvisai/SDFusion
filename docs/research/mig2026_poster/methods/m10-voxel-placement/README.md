# M10: voxel placement validator, learned judge, RL and data generation (#186 to #199)

**Question.** Can a learned validator tell a real build order (placing blocks into a building) from
an invalid one, and can it serve as the reward for generating buildings piece by piece?

## Approach
Treat a building as a sequence of block placements. Train a validator on real prefixes versus legal
swaps, then use it to rank, to drive a tournament, and as an RL reward. Every experiment is
pre-registered with a verdict rule written before scoring.

## Data inputs
Real buildings as placement sequences (`methods/voxel_placement/build_dataset.py`), the 714 held-out set,
`vp_data/` (a sibling directory outside git). Eval: 2,400 held-out buildings, 12 groups, 37,114 prefixes
with a legal swap.

## Algorithm
Validator (`validator.py`, `train_validator.py`, positive-unlabeled loss), legal-move mask
(`legal_mask.py`), baselines, corpus lookup, generator test, constraint ("cover-first") and taper
fixes, preference model and search, consensus, policy and RL (`rl_policy.py`, `tournament_rl.py`),
height regressor and conditioning, human audits. Prior-art notes #189, #190, #195, #197, #198 in
`docs/wayfinding/voxel-placement/`.

## Outputs and results
| experiment | verdict |
|---|---|
| validator pilot | **PASS**: arm A M1 AUC 0.822 vs reference 0.751, shuffled-label control 0.494 |
| corpus lookup | uninformative (best matched AUC 0.503 < 0.55): the validator is not just a lookup |
| constraint (cover-first) | CONSTRAINT HELPS, EXPLOIT REMAINS |
| taper | TAPER HELPS, EXPLOIT REMAINS |
| scale | SCALE DOES NOT HELP |
| policy | REWARD EXPLOITED (a statistical verdict, not a human one) |
| RL | NOT TRAINED (learning check T0 failed for both arms) |
| whole-building audit | HUMANS ACCEPT SEARCHED BUILDINGS |
| height conditioning | CONDITIONING FIXES HEIGHTS |
| first human audit | FAIL on H1, void as evidence (corrected in the note) |

## What went right
The validator genuinely discriminates (PASS with a clean negative control), and humans accept buildings
found by search over it.

## What did not
A policy trained against it finds exploits, and RL did not learn at the registered setting. The
reward is usable for search and ranking, not yet as a trained-policy reward.

## Code, evidence, branches
`scripts/voxel_placement/`, `docs/wayfinding/voxel-placement/`. Merged via PRs #216 to #221.
Pushed but not merged (throwaway): `prototype/building-game`, `prototype/datagen-pipeline`,
`prototype/piece-decomposition`. The sibling worktree `../SDFusion-vp` (branch
`voxel-placement-validator`) still has **uncommitted** edits (`town_generate_service.py`, `arms.html`,
`town.html`, `docs/wayfinding/footprint-town-demo/engine-sweep.md`); they were left untouched.

## Verify
`./methods/run voxel_placement --test`
