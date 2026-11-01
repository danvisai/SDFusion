# Whole-building human audit - pre-registration

*Written 2026-11-01, before any rating exists and before the page is built. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186), audit idea [#192](https://github.com/danvisai/SDFusion/issues/192).
Gates are agent-drafted, not owner-signed.*

## Why this audit

The block-level audits could not work: a single block cannot be judged by a person, and rounds 1 and 2 ended with
everything feeling right. The policy step then showed the validator rates searched buildings about 4x higher than real
ones, while their statistics (tall, half the footprint used) look wrong. Nothing yet says what a person thinks of
whole buildings. This audit asks that directly, where the differences are large enough to see.

## Question

Does a person find the validator-searched buildings less plausible than the unsearched ones? If yes, the validator's
high score on them disagrees with the person. If no, the statistical oddities are not (visibly) a problem to a person.

## Instrument

- 20 footprints, random draws (seed 0) from the 300 generator-test footprints, requiring the real building to have at
  least 10 blocks.
- Per footprint, four whole buildings with the same footprint and the same volume budget:
  - **real**: the real building;
  - **P1**: policy proposals, no search (N=1);
  - **P512**: policy proposals, best of 512 by the validator;
  - **R0**: random proposals, no search (N=1; the area rule is on). A deliberately rough control.
- All four are drawn with the same crop, scale, colours and two camera views. Order is shuffled per footprint. Labels
  are A to D. No block counts, no statistics and no validator score are shown.
- Questions: for each building, "could this be a real building?" yes / no / unsure; for each footprint, "which one looks
  best?" A to D or "can't pick".
- Rater: the owner, one person. No second rater. Run once.

## Metrics

- **A(arm)**: share of yes among yes/no answers for each arm (unsure dropped, unsure share reported).
- **Best(arm)**: share of footprints where the owner picked that arm as best (ties and "can't pick" excluded).
- **Validator agreement**: per building, the validator score per placement (mean over its placements, hidden from the
  rater). Report (a) the share of footprints where the owner's best pick is also the highest-scored building, and (b) the
  AUC of the score for the owner's yes against no, pooled over P1 and P512.
- 95% intervals by bootstrap over footprints.

## Instrument check (read first)

The audit is only read if it discriminates: **A(real) >= 0.70 and A(R0) <= A(real) - 0.30.** If not, the audit is
reported as non-discriminating (the round-1 failure mode, everything feels fine) and nothing below is read.

## Verdicts (if the instrument check passes)

- **HUMANS DISAGREE WITH THE VALIDATOR**: A(P512) <= A(P1) - 0.20.
- **HUMANS ACCEPT SEARCHED BUILDINGS**: A(P512) >= A(P1) - 0.10. The statistical oddities do not show up as a problem to
  the rater, so the exploit may matter less than the statistics say, or the rater cannot see it.
- **INCONCLUSIVE**: anything between.

Best(arm) and the validator-agreement numbers are reported next to the verdict and have no gate.

## Known limits recorded in advance

- 20 footprints and one rater give wide intervals (a share near 0.5 has a 95% interval of about +-0.22). A PASS-style
  reading near a bar is weak.
- Renders, not an interactive model. Two fixed views can hide a feature (a hole at the back, an inner void).
- Coarse blocks only, cells of 4 voxels, so a building looks stepped and blocky by construction. All arms share this.
- The owner knows the project and may guess which looks like an unsearched or searched building.
- This tests whether people see the exploit. It says nothing about how a trained agent would behave.

## Stop

After scoring, the result is written and committed and work stops for the owner. No retraining or follow-up starts
without a go.

## Record of changes before the first rating

(none yet)
