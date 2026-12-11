# Consensus network - pre-registration

*Written 2026-11-02, before any code, training or generation for this step. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186). Follows `human-preference-research.md` (355c05a),
`rl-audit-results.md` (3b4e959). Gates are agent-drafted, not owner-signed. Needs the owner's go before code starts.*

## Question

Is there one network that sits close to the three sources the owner likes (the imitation policy, the RL policies and
the validator), keeps real-building statistics, and is preferred by the owner to the imitation policy alone?

## Teachers (all existing, frozen)

| name | what | file |
|---|---|---|
| P1 | imitation policy | `vp_data/policy/model.pt` |
| RL | RL-A and RL-B; the RL teacher is the mean of their logits | `vp_data/rl/A/model.pt`, `rl/B/model.pt` |
| V | the validator, z-scored with `novelty/constants.json`, temperature 1 | `vp_data/runs/A/model.pt` |

All four models share the `Validator` architecture (d=128, 4 layers), so every shape matches. P1, RL-A and RL-B share
one starting point (RL started from P1); the validator does not.

Teacher distribution over a pool of legal candidate blocks at a state: q_P1, q_RL, q_V = softmax of each teacher's
logits over the pool (the same pool construction as `generate.py`, up to 512 uniform legal blocks).
**Consensus distribution** c(w) is proportional to q_P1^w1 * q_RL^w2 * q_V^w3 (a product of experts).

## Candidates

| id | what |
|---|---|
| D0 | student distilled from c(1,0,0): a noise control; it should reproduce P1 |
| D1 to D5 | student distilled from c(w) with w = (1,1,0), (1,0,1), (1,1,1), (2,1,1), (1,.5,.5) |
| M1 | weight average of P1, RL-A, RL-B (equal weights) |
| M1b | P1 + 0.5 * (mean(RL-A, RL-B) - P1) |
| M2 | weight average of P1, RL-A, RL-B and the validator. Exploratory test of the shared-start assumption; expected to fail |

Students start from P1 weights, train on the listwise KL(c(w) || student) over 64-block pools (the teacher pool's
softmax restricted to the 64), 4,000 steps, batch 32 states, AdamW lr 1e-4, bf16, seed 0, final weights taken once. State
mix: half from real train-building prefixes (area-legal states, as in `policy.py`), half from the student's own rollouts,
refreshed every 1,000 steps. Teachers see train buildings only.

## Footprint split (fixed now)

The 300 generator-test footprints split into **dev**: 100 (seed 3) and **test pool**: the other 200 minus the 40
footprints already used in the two whole-building audits. Weight choice uses dev only. The human pairs use the test
pool only.

## Record first, before training

On the dev footprints' real-prefix states: the 3x3 matrix of mean KL(q_i || q_j) between the teachers and each teacher's
mean entropy. Saved to `consensus/teacher_kl.json`. The closeness thresholds below are fixed against it and may be
revised only before any student trains, noted under "Record of changes".

## Stage A: statistics (no human), on dev, no search at test time (N=1), area rule

A candidate must pass all of:

- **A1 legality:** 0 illegal blocks, replay-checked.
- **A2 shape:** S1 KS <= 0.40 and S7 KS <= 0.30 against real (P1 had 0.25 and 0.05; RL-A 0.99 and 0.51); median
  footprint coverage >= 0.80.
- **A3 validator window:** validator score per placement within [3.2, 7.73] (P1 2.71, real 3.86; 7.73 is the old
  2x-real exploit limit). A candidate that is no better than P1 on the validator has nothing to offer.
- **A4 closeness (students only):** on dev real-prefix states, (i) mean KL(c || student) <= 0.10 nats, and
  (ii) for each teacher i, KL(q_i || student) is below the mean of KL(q_i || q_j) over the other two teachers. That is,
  the student is nearer to each source than the other sources are to it.

**Selection rule:** among passing candidates, the one with the lowest median KS over S1 to S8. Ties go to the higher
validator score. One candidate, S*, goes to Stage B. If none pass, the verdict is **CONSENSUS FAILS STATISTICS** and
no human step is run. If students pass A1 to A3 but fail A4 for every weight setting, that is **NOT A CONSENSUS**
and no human step is run. M1, M1b, M2 are exempt from A4 (they are not trained to a target) and may win on A1 to A3.

## Stage B: forced-choice pairs (owner, once)

70 pairs, side randomised, order shuffled, same renders and views as the earlier audits, no scores or counts shown,
"can't pick" allowed and excluded. Footprints from the test pool.

- **Instrument:** 10 pairs, real against R0 (random proposals). Real must win >= 8 of the decided ones. Otherwise
  **NON-DISCRIMINATING**, nothing else read.
- **Primary:** 30 pairs, S* against P1, at least 24 decided.
- **Secondary (ungated, reported):** 15 pairs S* against RL-A, 15 pairs S* against real.

Primary win rate w = S* wins among decided, with a 95% Wilson interval.

- **CONSENSUS PREFERRED:** w >= 0.65 and the Wilson lower bound > 0.5 (21 of 30 decided).
- **CONSENSUS NOT PREFERRED:** the Wilson upper bound < 0.5.
- **INCONCLUSIVE:** anything else, including fewer than 24 decided.

## Known limits recorded in advance

- One rater who knows the project, one seed, one distillation run per candidate.
- Weights are chosen from a fixed grid on statistics alone, which favours P1-like candidates. Human taste does not
  enter weight choice. That is deliberate, to keep the human test clean, and means a good weight setting may be missed.
- 30 primary pairs have wide intervals; even w = 0.7 has a lower bound near 0.52.
- Both teachers (RL, V) carry the validator's blind spots. A product of experts cannot remove a bias all three share.
- A consensus network says nothing about the pairwise-preference reward-model plan; that remains a separate step.
- A4 thresholds are drafted without having seen any teacher KL.

## Stop

If Stage A selects no candidate: write the result, commit, stop. After Stage B: score, write, commit, stop for the owner.

## Record of changes before first scoring

Made 2026-11-02 after writing the code and recording the teacher KL matrix, before any student trained or any candidate
was generated. Matrix: `consensus/teacher_kl.json` (800 dev real-prefix states, 100 buildings, 8 states each).

- **Teacher KL matrix (nats, mean KL(row || column), pools of up to 64 legal blocks):**

  | | P1 | RL | V |
  |---|---|---|---|
  | P1 | 0 | 3.87 | 0.82 |
  | RL | 1.54 | 0 | 0.91 |
  | V | 1.46 | 3.32 | 0 |

  Mean entropy P1 3.16, RL 3.20, V 3.48 (maximum for these pools 4.10). The "other sources" gaps that A4(ii) compares
  against are therefore P1 2.35, RL 1.23, V 2.39. **A4 thresholds are left unchanged** (consensus KL <= 0.10 and nearer
  to each teacher than the others are). Risk noted: the teachers are 1 to 4 nats apart, so 0.10 against the consensus is
  demanding and may fail for the sharper weight settings.
- **Pools are 64 for the matrix too.** The pre-registration says teacher pools of up to 512 and training pools of 64;
  the matrix and A4 use 64 so they are comparable with the students' loss.
- **Test pool is 173 footprints, not "200".** 300 - 100 dev = 200, minus the 27 of the 39 audit footprints that fell in the
  non-dev part (the two audits shared 1 footprint, and 12 fell in dev). `consensus/split.json` lists them.
- **Learning rate schedule:** AdamW lr 1e-4 with a 100-step linear warm-up, then constant; gradient clip 1.0, weight
  decay 0.01. Rollout refresh: 32 train buildings every 1,000 steps, students sample at N=1 from a pool of 512 legal
  blocks (as in the policy step). The first 1,000 steps use real-prefix states only (the student is still P1).
- **Cost measured in a smoke run:** about 1 s per step, so 4,000 steps is about 1.1 h per student before rollouts.
- Dev generations use `generate.py --subset <dev ids> --policy <model> --rule area --n 1`.
- Stage B code (the pair page) is not written yet; it depends on which candidate Stage A selects.
- **Gradient accumulation (recorded after the code review).** Six students at batch 32 ran out of GPU memory (about
  35 GB each), so `distill.py` splits each batch of 32 states into 4 chunks and accumulates (loss = KL summed over a
  chunk's states divided by the full batch size), which gives the same gradient as one batch. The first launches died
  before step 100 and were deleted; the second were stopped by the owner's decision to scale the data first. No student
  was completed, so no consensus result exists.
