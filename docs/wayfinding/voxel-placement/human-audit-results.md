# Human audit of the validator pilot - results

*2026-10-29. Pre-registration: `human-audit-preregistration.md` (gates committed before any label). Scored model:
pilot arm A, seed 0. One rater (the owner). Answers and keys: `audit-answers/`.*

## Round 1 (yes/no): all "yes", INCONCLUSIVE

57 of 60 answered, every one "yes", including swaps the model scored lowest. Read as a finding: swapped pieces are
legal small edits a person counts as still-a-building, so the pilot's negatives are mostly valid in this sample.

## Correction (rater's statement, after scoring): round 2 is void as evidence

The rater reports that every option felt right and they clicked at random. So H1 = 0.44 is a coin flip, not a
measurement of human perception, and H3 only compares the model with random clicks. The mechanical verdict below
is kept because it was pre-registered, but **it must not be read as "a person cannot tell real from swapped" or as
evidence about the model**. Reading it that way (as an earlier version of this file did) was wrong.

The rater's diagnosis of the design: one coarse block placed anywhere in a partly built building is still a
plausible architectural edit, so a one-block question carries no judgeable signal for a person, and the task was
neither simple nor detailed enough to answer. Rounds 1 and 2 together show the single-block unit is the problem.
The pilot's human-agreement question is therefore still open, and needs a unit of judgement a person can
actually discriminate (several placements, or a whole partial building), not one block.

## Round 2 (forced choice, 60 random pairs): mechanical FAIL, void as evidence

| | value | 95% interval |
|---|---|---|
| H1 human accuracy (can't tell = half) | **0.442** | 0.325 to 0.558 |
| H2 model accuracy, same 60 pairs | 0.783 | 0.683 to 0.883 |
| H3 human-model agreement (decided pairs) | **0.345** | 0.224 to 0.474 |
| can't-tell share | 0.083 | |

Mechanical verdict: **FAIL** (H1 < 0.55). Void as evidence: see the correction above.

Pair outcomes (human pick / model pick): human real+model real 15, human swap+model real 27, human real+model swap 9,
human swap+model swap 4, human can't tell 5 (all pairs the model got right).

## What this does and does not say

- Nothing about human agreement with the validator: the rater did not discriminate, so there is no human signal to
  compare against. The model's 0.78 on these pairs is just the pilot's M2 on a random subset.
- The pilot's result stands as it was: separation of real from swapped steps, with no human confirmation.
- Round 1's all-yes is the informative part: single-block swaps look fine to a person.

## Consequence for the route

A human audit at the level of one block cannot work. The next audit should judge whole partial buildings or short
runs of placements (the unit #192 actually describes: stacks the judge accepted), with a question simple enough to
answer and detail enough to see. Not yet designed or pre-registered.
