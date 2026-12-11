# Constraint fix: cover-first rule - results

*2026-11-02. Scored exactly as in `constraint-preregistration.md` (commit 237e9c3, written before generation). Agent-run,
one seed, v1 models, no human judgement, not owner-signed. Ticket [#202](https://github.com/danvisai/SDFusion/issues/202).*

## Verdict: CONSTRAINT HELPS, EXPLOIT REMAINS (C0 and C2 pass, C1 fails)

300 footprints, v1 validator, v1 policy P1 proposing, real volume budget, best of N proposals per step. Real score per placement 3.86.

| rule | N | S1 height KS | S7 ground-contact KS | median height (real 8) | median footprint covered (real 1.00) | score per placement | median KS, S1 to S8 |
|---|---|---|---|---|---|---|---|
| area | 1 | 0.25 | 0.05 | 10 | 1.00 | 2.71 | 0.24 |
| area | 512 | 1.00 | 0.77 | 16 | 0.48 | 15.34 | 0.61 |
| cover | 1 | 0.16 | 0.06 | 10 | 1.00 | 2.84 | 0.22 |
| cover | 8 | 0.28 | 0.03 | 11.5 | 1.00 | 6.83 | 0.23 |
| cover | 64 | 0.46 | 0.03 | 15 | 1.00 | 8.13 | 0.29 |
| cover | 512 | 0.50 | 0.04 | 16 | 1.00 | 7.69 | 0.28 |

## Gates

- **C0 (control sane and legal): pass.** N = 1: S1 KS 0.16, S7 KS 0.06, coverage 1.00. Replay of 346,999 blocks across the four arms: 0 illegal under the area rule.
- **C1 (exploit shrinks): fail, on one part.** From N = 1 to N = 512 the S7 KS rise is -0.02 (limit 0.20) and coverage stays 1.00 (limit 0.80), and the score is 7.69 against a limit of 7.73 (barely under). The S1 height KS rises 0.34 against a limit of 0.20.
- **C2 (improves on the area rule): pass.** The S1 rise falls from 0.74 to 0.34 and the S7 rise from 0.72 to -0.02, each far past the 0.25 bar.

## Reading

- The rule removed two of the three symptoms: footprints are fully covered (1.00 against 0.48) and ground contact matches real (S7 KS 0.04 against 0.77). The median search KS over S1 to S8 drops from 0.61 to 0.28.
- Height is untouched: best of 64 already reaches a median of 15 cells and best of 512 sits at the ceiling, 16 against real 8. The searched buildings are now full-footprint slabs stacked as high as the grid allows, not towers on half the footprint.
- The score per placement is still 2x real (7.69 against 3.86), so the validator still prefers these. The exploit moved to height, which the cover rule does not limit.
- A global height cap would not fix it cleanly: real buildings reach 15 of 16 at the 95th percentile (the cap that matches real height is footprint-dependent, which is a different rule and a new pre-registration).

## Limits

Statistics only, on the same S1 to S8 the rule targets. One seed. The 0.90 threshold was not tuned. No human judged these buildings, so
it is unknown whether full-footprint tall slabs read as buildings. Not run: a height rule tied to footprint size, retraining under the rule.

Files: `constraint/analysis.json`.
