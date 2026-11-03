# Taper rule - statistics results (part 1)

*2026-11-03. Scored exactly as in `taper-preregistration.md` (commit 0323ecf, written before generation). Agent-run, one seed, v1 models, no human
judgement, not owner-signed. The blind pair audit (part 2) is built and waiting for answers; it is not scored here.*

## Verdict: TAPER HELPS, EXPLOIT REMAINS (T0 and T2 pass, T1 fails by 0.01)

300 footprints, v1 validator, v1 policy P1 proposing, real volume budget, best of N proposals per step, rule `taper`. Real score per placement 3.86.

| rule | N | height KS | ground-contact KS | median height (real 8) | footprint covered | reached the volume budget | score per placement | median KS, S1 to S8 |
|---|---|---|---|---|---|---|---|---|
| area | 512 | 1.00 | 0.77 | 16 | 0.48 | - | 15.34 | 0.61 |
| cover | 512 | 0.50 | 0.04 | 16 | 1.00 | - | 7.69 | 0.28 |
| taper | 1 | 0.10 | 0.07 | 9 | 1.00 | 0.92 | 2.70 | 0.14 |
| taper | 8 | 0.20 | 0.03 | 10 | 1.00 | 0.99 | 5.80 | 0.20 |
| taper | 64 | 0.27 | 0.03 | 10 | 1.00 | 0.99 | 6.52 | 0.20 |
| taper | 512 | 0.31 | 0.03 | 10 | 1.00 | 0.99 | 6.43 | 0.20 |

- **T0 (control sane): pass.** N = 1: height KS 0.10, ground-contact KS 0.07, coverage 1.00; 0 illegal of 378,325 replayed blocks; 0.99 of buildings reach the volume budget at N = 512 (floor 0.90), so the rule does not dead-end builds.
- **T1 (exploit shrinks): fail, by 0.01.** Height KS rises 0.21 from N = 1 to N = 512 against a limit of 0.20. Ground-contact rise -0.04 (limit 0.20), coverage 1.00, score 6.43 against a limit of 7.73: all pass.
- **T2 (helps on cover): pass.** The height rise falls from 0.34 to 0.21 (bar: at least 0.10 lower).

## Reading

- The median height of the searched buildings drops from the grid ceiling (16) to 10, against real 8. The score per placement falls from 7.69 to 6.43, still 1.7x real.
- The miss is 0.01 over a pre-registered limit on one seed. That is a fail as registered. It is not evidence that the rule does not work, and it is not evidence that it does. Tuning `TAPER_MIN` to close it would be a new pre-registration.
- The stack of area, cover and taper rules has taken the median search KS over the eight statistics from 0.61 to 0.20 at N = 512.

## Limits

Statistics only, on the shape statistics the rules target. One seed. 0.20 chosen from real taper percentiles, not tuned on output. Whether the buildings look real is the open
question the pair audit is built to ask.
