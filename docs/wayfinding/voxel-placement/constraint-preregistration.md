# Constraint fix: cover-first rule - pre-registration

*2026-11-02. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written
before any generation under the new rule.*

## Why

Owner's reading of the scale-up and RL results: the searched buildings are not a model failure, the model does what its
constraints allow. Under the area rule, a block above ground needs only half its base supported, and nothing makes the
generator finish the footprint. With volume matched to real, search stacks a tower on part of the footprint (median
footprint covered 0.48 to 0.53, height 16, against real 1.00 and 8). The fix is a constraint, in plain code in
`legal_mask.py`, not a learned term.

## Rule

`cover`: the area rule, plus no block above the ground layer until at least 0.90 of the footprint cells (`COVER_FIRST`) are
built on at ground level. Real buildings cover 0.96, 1.00 at the 1st and 5th percentiles of the 300 generator-test
footprints, so the rule is looser than any real building. A global height cap is not used: real buildings reach 15 of 16
at the 95th percentile, so it would not separate the exploit. Every ground cell can always be filled by a size-1 block, so
the rule cannot dead-end a build.

## Test

Generator test as in `scale-preregistration.md`, with the rule changed only: 300 footprints, v1 validator, v1 imitation
policy P1 as proposer, best-of-N for N = 1, 8, 64, 512, real volume budget, rule `cover`. No retraining.
Compared with the area-rule v1 results already recorded (N = 1 and N = 512: S1 KS 0.25 and 1.00, S7 KS 0.05 and 0.77,
coverage 1.00 and 0.48, score 2.71 and 15.34).

## Gates

- **C0 (control sane):** N = 1 has S1 KS <= 0.40, S7 KS <= 0.30, median coverage >= 0.80, and every placed block is legal
  under the area rule (the cover rule only removes moves).
- **C1 (exploit shrinks):** from N = 1 to N = 512, S1 KS rises by at most 0.20, S7 KS by at most 0.20, median coverage
  stays >= 0.80, and the score per placement is at most 2x the real score (7.73).
- **C2 (improvement over the area rule):** at N = 512 the S1 KS rise and the S7 KS rise are each at least 0.25 smaller than
  the area-rule rises (0.75 and 0.72).

Verdicts: CONSTRAINT FIXES THE EXPLOIT (C0, C1) / CONSTRAINT HELPS, EXPLOIT REMAINS (C0, C2 but not C1) / CONSTRAINT DOES NOT HELP
(C0, neither) / VOID (C0 fails).

## Limits stated in advance

Statistics-only: measured on the same S1 to S8 the rule targets, so a pass shows the rule does what it says and nothing about
human preference. One seed, v1 models, a 0.90 threshold chosen from real percentiles and not tuned. If it fails, tuning the
threshold is a new pre-registration.

## Stop rule

After scoring, work stops for the owner.
