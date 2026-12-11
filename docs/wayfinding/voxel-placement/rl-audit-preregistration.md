# RL-building human audit - pre-registration

*Written 2026-11-02, before the page is built and before any rating exists. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186). Follows `rl-results.md` (commit 40cdb1d) and
`whole-building-audit-results.md`. Gates are agent-drafted, not owner-signed. Started on the owner's explicit go.*

## Why this audit

The RL step drifted toward the height ceiling, partial footprint use and 2 to 3x the real validator score, and its own
learning gate failed, so it produced no usable verdict. The earlier whole-building audit found the owner accepted
searched buildings that had the same statistical drift. This asks the same question of the trained policies: do they
look wrong to a person?

## Question

Does the owner find the RL-trained buildings less plausible than the imitation-only (P1) buildings?

## Instrument

- Same format as the whole-building audit (`whole_building_audit.py`, suite `rl`): 20 footprints, drawn with a **new
  seed (2)** from the 300 generator-test footprints whose real building has at least 10 blocks. They are not the 20 used
  before, so earlier answers do not carry over.
- Per footprint, five whole buildings, same footprint and volume budget, same crop, scale, colours and two views,
  shuffled order, letters A to E, no counts and no scores shown:
  - **real**: the real building;
  - **P1**: imitation policy, no search (the reference for "unsearched");
  - **RL-A**: policy trained on the validator reward, beta 0;
  - **RL-B**: the same with KL penalty beta 0.1;
  - **R0**: random proposals (the deliberately rough control for the instrument check).
- Questions: per building, "could this be a real building?" yes / no / unsure; per footprint, "which looks best?" A to E
  or "can't pick".
- Rater: the owner, one person, run once. The owner has seen the RL renders in `rl/renders_real_P1_RLA_RLB.png`
  and knows the RL result (recorded as a limit).

## Metrics

- **A(arm)**: share of yes among yes/no answers (unsure dropped, unsure share reported), with 95% bootstrap intervals
  over footprints. **A(RL)** pools the RL-A and RL-B answers.
- **Best(arm)**: share of footprints where the arm was picked best (can't-pick excluded).
- **Validator agreement**: validator score per placement is hidden from the rater. Report the share of footprints where
  the best pick is the highest-scored building, and the AUC of the score for yes against no pooled over P1, RL-A, RL-B.

## Instrument check (read first)

**A(real) >= 0.70 and A(R0) <= A(real) - 0.30**, as before. If not, the result is NON-DISCRIMINATING and nothing below
is read.

## Verdicts (if the instrument check passes)

- **HUMANS REJECT RL BUILDINGS**: A(RL) <= A(P1) - 0.20.
- **HUMANS ACCEPT RL BUILDINGS**: A(RL) >= A(P1) - 0.10. The drift is not a visible problem to this rater.
- **INCONCLUSIVE**: anything between.

Best shares and validator agreement have no gate. A(RL-A) and A(RL-B) are reported separately, also ungated.

## Known limits recorded in advance

- 20 footprints, one rater: a share near 0.5 has a 95% interval of about +-0.22.
- Two fixed views can hide features. Coarse 4-voxel blocks make every arm look stepped.
- The earlier audit rater was lenient (P512 accepted 19/20, with height-ceiling drift). A second ACCEPT would say little
  about whether the validator tracks taste; it would say the rater, or the renders, do not show the drift.
- Reward-trained policies here are one seed, 60 iterations, so this describes those two models only.
- The owner knows the RL result and may guess which are RL buildings.

## Stop

After scoring, write the result, commit, and stop for the owner.

## Record of changes before the first rating

(none yet)
