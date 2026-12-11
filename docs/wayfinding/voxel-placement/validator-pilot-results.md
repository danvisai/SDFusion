# Validator pilot - results

*2026-10-28. Scored once, as registered in [validator-pilot-preregistration.md](validator-pilot-preregistration.md)
(committed `f2fe72b`, before any arm was scored). Raw numbers: `validator-pilot-results.json`. Effort #186.*

## Verdict: PASS (pilot gates, agent-drafted, not owner-signed)

Eval: 2,400 held-out buildings, 12 groups, 37,114 prefixes with a legal swap. Reference baseline is B1 (M1 0.751, M3 0.359);
B0 scored M1 0.665.

| arm | loss | M1 AUC | M2 paired | M3 top-1 of 8 |
|---|---|---|---|---|
| **A (primary)** | PU, theta 0.10 | **0.822** | 0.810 | 0.422 |
| B | plain BCE | 0.827 | 0.813 | 0.431 |
| C | PU, theta 0.30 | 0.787 | 0.775 | 0.378 |
| D | A, labels shuffled | 0.494 | 0.459 | 0.103 |

| clause | bar | arm A / data | result |
|---|---|---|---|
| K1 | M1 >= reference + 0.02 = 0.771 | 0.822 | clear |
| K2 | M1 >= 0.60 | 0.822 | clear |
| K3 | arm D M1 in [0.48, 0.52] | 0.494 | clear |
| P1 | M1 >= reference + 0.05 = 0.801 | 0.822 (+0.071) | pass |
| P2 | M3 >= 0.25 | 0.422 | pass |
| P3 | skipped prefixes <= 10% | 5.0% train, 3.3% eval | pass |

## Second seed (added after the first scoring)

Arms A, B and D re-trained with seed 1 (same data, same schedule). Seed 1 was run after the verdict and the verdict
does not depend on it. Arm C was not repeated.

| arm | seed 0 M1 | seed 1 M1 | seed 0 M3 | seed 1 M3 |
|---|---|---|---|---|
| A | 0.822 | 0.822 | 0.422 | 0.425 |
| B | 0.827 | 0.826 | 0.431 | 0.429 |
| D (shuffled) | 0.494 | 0.506 | 0.103 | 0.140 |

- The result is stable: A moves 0.0006 AUC between seeds and B moves 0.0006. The seed-1 verdict is also PASS, and
  D is inside the 0.48 to 0.52 band both times.
- **B beats A by the same 0.005 AUC in both seeds**, so the small gap is not seed noise. Plain cross-entropy is
  slightly better than the PU loss at theta 0.10 on this task; the PU loss shows no benefit.
- Renders: `renders/validator_pilot_armA_seed0.png` (random draws, not hand-picked).

## What it says, and what it does not

- The model reads context the baseline cannot. Beating B1 by 0.071 AUC means the placed-block list carries signal
  beyond the candidate's own features plus cheap counts. Per-group M1 for A ranges 0.768 (legacy0) to 0.877
  (Calgary); every group is above the reference baseline's overall 0.751.
- **The positive-unlabeled loss did nothing useful here.** At theta 0.10 it ties plain BCE (B is 0.005 AUC
  higher, inside what a second seed could move); at theta 0.30 it is worse by 0.035. theta is not measured, so
  this does not say PU is wrong, only that this pilot found no benefit. The arms were reported as sensitivity
  and are not used to pick a winner.
- **Shortcuts exist.** A context-free baseline already reaches M1 0.665, so a swapped piece is partly
  recognisable from its own size and position. Part of A's 0.822 is that, which is why the gate is relative to
  the baseline and not to 0.5.
- Not shown: agreement with a human's "can this still become a building" click (#192 audit not run), any
  ability to guide generation, or behaviour on fine blocks, straightened or rotated buildings.

## Monitoring peeks

At each epoch end the live monitor scored the checkpoint on the eval set (`validator-pilot-peeks.jsonl`, 15 records).
They were for watching only. No checkpoint was selected, no run was stopped or changed, and the verdict uses the
final-epoch score. Arm A read 0.809 -> 0.813 -> 0.820 -> final 0.822 across epochs, so the peeks and the final agree.

## Limits

Two seeds for A, B, D and one for C; coarse blocks (>= 4) only; raw orientation; eval lacks Melbourne, SanFrancisco and Yarra.
Arm C has one seed. The A-versus-B gap is consistent across two seeds but small (0.005 AUC).
