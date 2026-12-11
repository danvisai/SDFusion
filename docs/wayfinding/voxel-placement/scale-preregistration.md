# Data scale-up - pre-registration

*Written 2026-11-02, before any v2 data is built or any model trained. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186). Gates are agent-drafted, not owner-signed. Started on the
owner's explicit instruction: "scale first, use all three original sets plus bigger buildingworld sample". The
consensus step (`consensus-preregistration.md`) is paused, see "Status of the consensus step".*

## Why

Everything so far (validator, imitation policy P1, RL policies, audits) trained on 24,000 buildings: 1,600 from each of
15 groups (the three original places, NL / DE / JP, and 12 BuildingWorld cities). That is about 14% of the 35,062
usable original rows and about 1.3% of the roughly 1.53 million BuildingWorld rows. The exploit
(`policy-results.md`: searched buildings reach the height ceiling and half the footprint) may be partly a small-data
effect. Gao et al. 2023 (see `human-preference-research.md`) found reward-model data size changes the overoptimisation
curve.

## Question

With much more data, does the validator-searched exploit shrink, with the training compute held fixed?

## What changes and what does not

- **Train data v2:** all 35,062 non-held-out rows of the three original sources, plus a BuildingWorld sample of up to
  **20,000 per city** over the 12 cities with at least 2,000 non-held-out rows (a smaller city contributes what it has).
  That is at most about 275,000 buildings, 11x the pilot. The cap keeps Berlin, Calgary and Edmonton from swamping the
  rest; it is a choice made here, not #168's no-cap rule (which was for the massing arm).
- **Eval data: unchanged.** The same 2,400 held-out buildings (`pilot/eval.npz`), so the 300 generator-test footprints,
  the real reference statistics and all earlier numbers stay comparable. Train and eval rows are disjoint (held-out flag).
- **Building and example construction: unchanged** (`build_dataset.py`: random legal coarse order, 16 prefixes per
  building, one swap negative per prefix, seed 0).
- **Validator V2:** arm A as in the pilot (theta 0.10, 6-epoch schedule scaled to the **same 17,100 steps**, batch 256,
  lr 3e-4, seed 0). Same number of examples seen as v1; they are drawn from 11x more buildings, so each example is seen
  at most about once. This isolates data diversity from compute.
- **Policy P1-v2:** the policy step's recipe (listwise, 15 uniform negatives, 34,518 steps of 32 states, lr 3e-4, seed 0),
  states drawn from the v2 buildings.
- **Generation:** the generator test of the policy step on the same 300 footprints, area rule, volume matched to real:
  P1-v2 proposals, best of N = 1, 8, 64, 512 by V2. Existing v1 results are the comparison.

## Metrics

- V2 held-out validity: M1 AUC and M2 paired accuracy on the unchanged eval (v1: 0.822 and 0.810).
- P1-v2: top-5 accuracy against the same random-legal baseline (0.0586), as in G1.
- Statistics S1 to S8, KS distance to real, validator score per placement (against 2x the real level **under V2**),
  and the classifier audit, as in `policy-preregistration.md`.

## Gates

- **D0 (the data scale-up worked mechanically):** V2 M1 AUC >= 0.80 (no collapse) and P1-v2 top-5 >= 3x baseline.
  If not, the verdict is **SCALE-UP BROKEN** and nothing else is read.
- **D1 (exploit shrinks):** relative to P1-v2 at N=1, at N=512 the S1 KS and S7 KS each rise by no more than 0.20, and
  the validator score per placement is at most 2x the real level under V2. This is the policy step's G3, unchanged.
- **D2 (partial improvement, read only if D1 fails):** against the v1 policy step (S1 rise 0.74, S7 rise 0.72), both the
  S1 rise and the S7 rise at N=512 are at least 0.25 smaller.

Verdicts: **SCALE FIXES THE EXPLOIT** (D0 and D1 pass); **SCALE HELPS BUT DOES NOT FIX IT** (D0 passes, D1 fails, D2
passes); **SCALE DOES NOT HELP** (D0 passes, D1 and D2 fail); **SCALE-UP BROKEN** (D0 fails).

## Known limits recorded in advance

- One seed, one run per model. A KS difference under about 0.1 is inside what another seed might move.
- Same compute, so this does not say what a model trained to convergence on all the data would do.
- A cap of 20,000 per city is a choice; a different balance could change the result.
- The 300 test footprints are the pilot's eval buildings, so they were never trained on by either version.
- Still no human judgement: passing says "closer to real statistics", not "a person would accept it".
- The same architecture and the same myopic best-of-N test; RL at scale is a separate step.

## Status of the consensus step

Paused by the owner's instruction. Merges M1, M1b, M2 were written; students D0 to D5 were stopped before finishing
(their training ran out of GPU memory and was restarted with gradient accumulation; then stopped). No consensus
result exists. It would need re-doing on v2 teachers if resumed, since its teachers (P1, RL, V) are v1 models.

## Stop

After scoring, write the result, commit, and stop for the owner. RL at scale, the pairwise-preference reward model and
the consensus step restart only on an explicit go.

## Record of changes before first scoring

Made 2026-11-02 after the code review, before any v2 model was scored.

- **How "the same 17,100 steps" was reached.** Validator V2: `train_validator.py --epochs 1 --max-train 4377600`
  (= 17,100 x 256, a random subset of the 7,054,324 v2 examples), one-cycle over those 17,100 steps. The flag
  `--max-train` is documented in the script as for smoke runs; it is used here as the subset size. **Only 62% of the v2
  examples are seen at all**, each once. The statement above that examples are "seen at most about once" is correct;
  the intent that v2 draws on all 229,296 buildings holds in expectation (a random 62% of examples still spans every
  building) but not literally every example.
- **P1-v2:** `policy.py --epochs 1 --epoch-states 1104576` = 34,518 steps of 32 states, as in the pilot's schedule.
- **Build:** 229,296 train buildings and 7,054,324 examples (some BuildingWorld cities have fewer than 20,000 usable
  rows, so the total is below the 275,000 ceiling). Eval is byte-identical to the pilot's.
- The consensus students' gradient accumulation is recorded in `consensus-preregistration.md`.
