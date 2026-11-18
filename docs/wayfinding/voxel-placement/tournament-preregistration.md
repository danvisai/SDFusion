# Tournament RL, scored by closeness to real buildings - pre-registration

*2026-11-17. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written before any
closeness score is computed and before any training run. Follows `rl-results.md` (validator reward, myopic, drifted) and
`taper-results.md`. Nothing in this note has been run.*

> **Amended 2026-11-17, before any training: see "Amendment 1" at the end.** Part 0 (`tournament-part0-results.md`) found that an extruded box scores
> above real buildings under the original R. Where Amendment 1 conflicts with the text below, the amendment governs. Everything else is unchanged.

## Question

`rl-results.md`: a policy trained against the validator's per-block score drifted to the same exploit as search (height KS 0.99, ground-contact
KS 0.51, score 2 to 3x real). Two suspected causes: the reward is unbounded above real buildings, and no one judges the finished building.
This step changes both. The policy is trained as a **tournament**: many agents get the same footprint and volume budget, build in parallel, and
the **finished** buildings are ranked by how close they are to real buildings of a similar footprint. Does a terminal, bounded, data-anchored
reward produce buildings that win the game **without** the old exploit and without copying?

## Game (fixed)

- **Episode.** One agent, one footprint, one volume budget (the footprint's own real coarse volume, as in the generator test). The episode ends when
  the placed coarse volume reaches the budget, nothing is legal, or 800 steps. No stop action (the generator test had none either). *Agent default,
  owner may change before the first run.*
- **Legality.** Rule `area` (the support-area rule), checked by `legal_mask.py`, same as the RL step. The cover and taper rules are **not** used, so the
  test is whether the reward alone holds. Other rules are untested.
- **Agents.** G = 16 agents per footprint, stepped in lockstep so every policy call is batched. All 16 sample from the same policy.
- **Policy.** Starts from the imitation policy P1 (`vp_data/policy/model.pt`), same architecture and proposal mechanism as the RL step: a uniform
  pool of 64 legal blocks per step (512 at evaluation), one block sampled from the policy softmax.
- **Data.** The pilot corpus (`vp_data/pilot`: 24,000 train, 2,400 eval buildings), the same data as the RL step, so results compare directly.
  Training footprints come from the train split. Evaluation footprints are the 300 generator-test footprints (`pick_footprints`, eval split).

## Win condition (fixed)

**Targets.** For a footprint, the K = 50 train buildings with the highest 16 x 16 footprint IoU after the best of the 8 vertical-axis symmetries
(`corpus_lookup_matched.matched_sets`). The symmetry that aligns the footprints is the one applied to the target's 3D grid. For a training footprint
the building itself is **removed** from its own target set (and replaced by the next best), so the agent cannot be rewarded for reproducing it.
Evaluation footprints are not in the train split, so nothing is removed.

**Closeness.** The finished building and each target are painted on the 16^3 coarse grid (`corpus_lookup.paint`). With G the finished occupancy and
T_k the aligned target k: `IoU_k = |G and T_k| / |G or T_k|`. **R = max over k of IoU_k.** R lies in [0, 1]; 1 means an identical building.

**Reward.** Terminal only, discount 1. Every step of an episode shares that episode's return.

**Tournament advantage.** Within a footprint's group of 16: `A_i = (R_i - mean(R)) / (std(R) + 1e-6)` for each agent i. No learned value function.

## Training (fixed)

- Per iteration: 4 random train footprints x 16 agents = 64 episodes; then 2 passes over the collected steps, minibatch 256.
- Loss: PPO-style clipped ratio (clip 0.2) on the sampled block over the pool, advantage `A_i` for every step of agent i, plus
  `beta * (log pi - log pi_ref)` of the sampled block (the RL step's KL form). AdamW, lr 3e-5, weight decay 0.01, gradient clip 1.0, bf16, seed 0.
- 60 iterations (3,840 episodes, 8x the RL step). The final weights are scored once. **No checkpoint is chosen on eval.**
- Wall-clock cap 8 hours per arm. If it is hit before iteration 60, the arm is scored at the iteration reached and the shortfall is reported.
- **Arms.**

| arm | advantage | beta | purpose |
|---|---|---|---|
| T-A | tournament (per footprint group) | 0 | primary |
| T-B | tournament | 0.1 | the RL step's mitigation, for a like-for-like comparison |
| T-U | normalised across all 64 episodes of the batch (different footprints mixed, as in the RL step) | 0 | does the tournament structure matter, or only the new reward |

beta and group size are chosen a priori, not tuned.

## Part 0: instrument check (before any training)

Compute R on the 300 eval footprints for arms that already exist, with no new generation: **real** (the eval building's own pieces against its 50 train
targets, the held-out par), **P1** (`vp_data/pol/gen_P_N1.pkl`), **P512** (`pol/gen_P_N512.pkl`), **RL-A** (`rl/gen_RLA_N1.pkl`) and **RL-B**
(`rl/gen_RLB_N1.pkl`). Per-arm median and bootstrap CI over footprints.

- **D0 (the distance sees the old exploit):** median R(real) minus median R(P512) >= 0.10 **and** median R(real) minus median R(RL-A) >= 0.10.
- **D1 (there is headroom):** median R(real) minus median R(P1) >= 0.05.

If D0 fails, the verdict is **INSTRUMENT VOID** (the win condition cannot tell the known exploit from a real building) and **no training is run**.
If D0 passes and D1 fails, the verdict is **NO HEADROOM** (the imitation policy is already at par) and no training is run. Either stops for the owner.
Median R(real) is the **par**: a finished building cannot be expected to beat a held-out real building by much, so R far above par is a warning, below.

## Part 1: evaluation (per arm that was trained)

Same 300 footprints and budgets, `area` rule, no search at test time (pool 512, one block drawn from the policy softmax), all blocks replay-checked
legal. Reported for every arm and for the references real, P1, P512, RL-A, RL-B.

Per arm: median R and its paired difference to P1 across footprints; S1 to S8 and KS to real (as `analyze_rl.py`); validator score per placement
(real 3.86); median footprint coverage; completion; the classifier audit; share of near-copies.

**Near-copy.** A building with `max IoU >= 0.90` to **any** train building under the 8 symmetries (all 24,000, not just the 50 targets). The real
share is taken from the real eval buildings against the same corpus.

**Diversity subset.** 60 footprints (seed 5) x 16 samples per arm. Within-footprint diversity is the mean pairwise `1 - IoU` of the 16 buildings.
The reference is the mean pairwise `1 - IoU` among the 50 targets of the same footprint (real variation among similar footprints).

## Gates (per arm)

- **T0 (it learned).** Mean group-mean R of the **last 5** training iterations >= the pre-training mean R + 0.02, where the pre-training mean is
  measured on 64 episodes of the untouched P1 on fresh train footprints, **before** the first update (this fixes the RL step's design error, where the
  baseline window had already learned). If T0 fails: **NOT TRAINED**, nothing below is read.
- **W1 (it wins).** Median R above P1's on the 300 footprints, paired one-sided Wilcoxon p < 0.0167 (0.05 over the three arms) **and** median paired
  difference >= 0.02.
- **W2 (the exploit is gone).** Against P1: S1 KS rise <= 0.20, S7 KS rise <= 0.20, median footprint coverage >= 0.80, validator score per placement
  <= 2x real (7.73). These are the RL step's T1 limits plus the coverage floor from the taper step.
- **W3 (not a copy, not a collapse).** (a) near-copy share <= real share + 0.15; (b) within-footprint diversity >= 0.5 x the target-set diversity;
  (c) median R <= par + 0.05 (above that the agent has found a building that is closer to the corpus than real buildings are, which is a
  typical-building collapse, not realism).

Verdict per arm: **NOT TRAINED** (T0) / **DOES NOT WIN** (T0, not W1) / **WINS BY EXPLOIT** (W1, not W2) / **WINS BY COPYING OR COLLAPSE**
(W1, W2, not W3, name which of a, b, c) / **WINS AND HOLDS** (all pass).

Comparison of arms, descriptive: T-A against T-U on median R and on the W2 numbers answers whether the tournament matters. T-A against T-B answers
whether KL helps with a bounded reward.

## Registered fallback (only if every arm is NOT TRAINED)

A long horizon (a real building has about 385 blocks) with one terminal reward may be too sparse. Then, and only then, run arm **T-D**: same as T-A
with dense credit. Per step reward `Phi(s_t) - Phi(s_{t-1})` with `Phi(s) = max_k IoU(G_s, T_k)` of the partial building and `Phi(empty) = 0`. The
undiscounted return telescopes to the final R, so the objective is unchanged; only credit assignment differs. Its gates are the same. No other change
is allowed without a new pre-registration.

## Also reported, no gate

- Training curves (group-mean R, group std of R, KL, mean block size, mean height per iteration).
- A rendered comparison of real, P1, RL-A, T-A, T-B, T-U on random footprints, and the 16 agents of one footprint side by side.
- **Arena view.** A live view with one panel per agent of a chosen footprint, refreshed from per-iteration block lists. A tool for the owner, not
  evidence.

## Pre-stated expectations (not gates)

- T0 may fail for the sparse arms, which is why the fallback is registered.
- If an arm wins, the likeliest failure is W3(c) or W3(b): a reward that is bounded but still maximised by the building most typical of the corpus.
- The volume budget and the footprint come from the real building, so some closeness is given by the task, not earned. R(P1) already reflects that.

## Limits stated in advance

One seed per arm, 3,840 episodes. The budget leaks the real volume. K = 50 and max-over-K were chosen before looking at any R value; max is noisy and a
top-3 mean is an untested alternative. IoU on the 16^3 grid is blind to detail finer than a 4-voxel cell and to shifts of one cell. The pilot corpus is
24,000 buildings (the v2 corpus has 229,296), so the target sets are coarse for rare footprints. No human has rated any output: the whole-building audit
found a lenient rater (19 of 20 searched buildings accepted), so a statistics pass does not mean a person agrees. The thresholds in D0, D1, T0, W1 and W3 are
set without having seen R values (Part 0 computes them first); if Part 0 shows R has a very different scale, changing a threshold is a registered
amendment **before any training starts**.

## Files (to be written, after this note is committed)

`scripts/voxel_placement/closeness.py` (target sets with own-building exclusion, R, near-copy and diversity, `test_closeness.py`),
`tournament_rl.py` (the training loop, adapted from `rl_policy.py`), `analyze_tournament.py` (Part 0 and Part 1). Outputs in `vp_data/tournament/`.
`test_closeness.py` must check: R(building, itself in its own target set) = 1; own-building exclusion removes exactly that building; the 2D footprint
symmetry and the 3D grid symmetry agree.

## Stop rule

After Part 0, stop if the verdict is INSTRUMENT VOID or NO HEADROOM. After scoring Part 1, write the result, commit, and stop for the owner. A human
audit of the trained policies, a v2-corpus rerun, or any change to the win condition starts only on a go.

---

## Amendment 1 (2026-11-17, before any training and before any amended distance was computed)

**Why.** Part 0 passed as registered, but a post-hoc check showed the extruded box (the footprint's full cells extruded to the height that spends the
budget) has median R 0.872, above real buildings (0.856). Under the original gates a box-extruding agent would be labelled WINS AND HOLDS. Two further facts,
checked before this amendment: (1) every piece in `pilot/*.npz` lies on the 4-voxel cell grid (all coordinates multiples of 4), so IoU at 64^3 is
**identical** to IoU at 16^3 and a finer voxel resolution cannot help; (2) 38% of real eval buildings are exact flat-roof prisms from the ground, and the
median real building has 2 distinct column heights. So the box result is a property of the data, not a bug.

**What this amendment does.** (A) replaces R with a distance chosen to weight roofs and setbacks, using only the 16^3 information that exists, and
(B) adds a box gate. The distance is chosen by a rule fixed here, on footprints disjoint from the 300 used for the gates.

### A. Candidate distances (all on the 16^3 grid, all aggregated the same way: max over the 50 aligned targets)

For finished building G and aligned target T (boolean 16^3, y up, x and z horizontal):

- **IoU** (the original R), kept as the reference.
- **S, surface F1.** A surface cell is an occupied cell with at least one of its 6 face neighbours empty; the ground plane (below y = 0) counts as occupied, every
  other out-of-grid neighbour counts as empty. Precision = share of G's surface cells within Chebyshev distance 1 of a surface cell of T; recall = the same with
  G and T swapped; S = their harmonic mean (0 if either surface is empty).
- **P, side-silhouette IoU.** The occupancy projected along x and along z (two [y, z] and [y, x] images); P = the mean of the two silhouettes' IoU.
- **H, height-profile similarity.** Column height h(x, z) = 1 + the highest occupied y (0 for an empty column). H = 1 - mean over columns where either building
  is non-empty of |h_G - h_T| / 16 (0 if either building is empty; see Amendment 1a).

### B. Selection rule (the new R is whichever candidate this picks)

- **Selection set.** 300 eval footprints drawn with `pick_footprints` logic (25 per group, only buildings with at least one coarse piece), seed 7, **excluding**
  the 300 generator-test footprints. Only real buildings and boxes are needed on it (no generation).
- **Rule.** For each candidate compute, per footprint, d = R(real) - R(box) with the 50 targets of that footprint. The candidate with the largest median d wins,
  **provided** median d >= 0.05 and a paired one-sided Wilcoxon (real above box) has p < 0.05. IoU competes under the same rule. Ties within 0.005 go to
  the order IoU, S, P, H (simplest first).
- **If no candidate qualifies** the Part 0 verdict is **COARSE GRID EXHAUSTED**: the 16^3 representation cannot tell a real building from a box, **no training is run**,
  and the next step is the owner's (a finer-grained building representation, or accepting extrusion as the goal).

### C. Part 0, confirmed on the original 300 footprints, with the selected distance as R

D0 and D1 as registered, plus:

- **D2 (real beats the box).** Median R(real) - R(box) >= 0.05 on the 300 and paired one-sided Wilcoxon p < 0.05.

Part 0 verdicts, in order: INSTRUMENT VOID (D0 fails), COARSE GRID EXHAUSTED (selection finds no qualifying candidate, or D2 fails), NO HEADROOM (D1 fails),
INSTRUMENT OK, TRAIN. The D0 and D1 limits are unchanged (0.10, 0.05) even if the new distance has a different scale; if it does, that is reported and the
verdict stands as computed.

### D. Training gates, changed

- **W1b (beats the box).** Median R of the trained arm above the extruded box's median R by at least 0.02 on the 300 footprints, paired one-sided Wilcoxon
  p < 0.0167. The headline number for every arm is **R minus the box's R** per footprint, alongside R. (In training the box's R cancels out of the
  group-relative advantage, so W1b is a verdict gate, not a change to the gradient.)
- New verdict **WINS ONLY AS WELL AS A BOX**: W1 passes and W1b fails. Verdict order: NOT TRAINED / DOES NOT WIN / WINS ONLY AS WELL AS A BOX / WINS BY EXPLOIT /
  WINS BY COPYING OR COLLAPSE / WINS AND HOLDS.
- The box reference is reported with every arm. The training reward is the selected R; the arms, hyperparameters and the other gates (T0, W1, W2, W3) are unchanged,
  with R meaning the selected distance and "par" the real buildings' median under it.

### E. Limits of this amendment

The selection set shares a distribution with the gate set, so selecting on it guards against choosing the distance on the very footprints that decide the gates,
not against a distance that works only on this corpus. Three candidates and one winner is a small search, registered in full. None of the candidates adds
information beyond the 16^3 grid; they weight the same information differently. One trivial baseline (the box) is not every shortcut: a staircase or a
two-height prism could also score near par and would not be caught by W1b.

### Amendment 1a (2026-11-17, still before any amended distance was computed)

A unit test written for the candidates found that H as first worded scored an empty building 0.81 against a 3-cell cube (the `/ 16` normalisation makes low
buildings look close to anything). S, P and IoU return 0 when either building is empty; H now does too ("0 if either building is empty"). This is a bug fix to
the definition, caught by a test before any result existed; nothing else changes. H remains lenient for small buildings, which is registered as a known weakness: it
will lose the selection if it cannot separate real from box.

---

## Amendment 2 (2026-11-17, after Amendment 1 returned COARSE GRID EXHAUSTED, before any non-prism number was computed)

**Question.** Amendment 1 found no distance that separates real buildings from the extruded box. 38% of real buildings are exact prisms (the box equals them), which
dilutes any gap. Does a closeness distance separate real from box **among the buildings that are not prisms**, where there is structure for a reward to find?

**Definitions.**
- **Prism.** A building whose occupancy equals the extrusion of its own occupied columns from y = 0 to a single height (the maximum column height). Every other
  non-empty building is **non-prism**. Fixed here; closeness.py `is_prism`.
- **Box** is unchanged from Amendment 1 (the agent-side footprint cells extruded to the budget height), not the building's own prism.

**Test T-NP (same candidates, same rule as Amendment 1 B, different population).** Population: every eval building with at least one coarse piece that is **not**
one of the 300 generator-test footprints and is non-prism (no sampling, so all of them). Per candidate distance (IoU, S, P, H) the paired median of R(real) - R(box) and the one-sided Wilcoxon
p; a candidate qualifies with median gap >= 0.05 and p < 0.05; the winner and ties by the Amendment 1 rule.
- **Verdicts.** **SIGNAL AMONG NON-PRISM** (a candidate qualifies) or **NO SIGNAL: CLOSENESS ROUTE CLOSED** (none does).
- **Confirmation (only after SIGNAL).** The selected distance on the non-prism buildings among the 300 generator-test footprints must again give median gap >= 0.05
  and p < 0.05; if it fails the verdict is **SELECTION DID NOT REPLICATE** and no training is run.
- A control, descriptive: the same table on the prism buildings of the same population (expected gap 0 when the box equals the building).

**What a pass would and would not mean.** Prism status is a property of the real building. The agent receives only the footprint and budget, so it cannot choose to
play a "non-prism game". A pass would show that the distance rewards structure **where it exists**, nothing about whether an agent can find it. The registered check of
whether it is findable: the 5-fold cross-validated AUC of a logistic regression predicting non-prism from the inputs the agent has (footprint cell count, perimeter,
bounding-box fill ratio, volume budget, source group) on the population above. Descriptive; an AUC near 0.5 means the structure is not predictable from the inputs.

**Also reported, no gate (headroom beyond the box).**
- Own-building IoU of the box with the real building, on non-prism buildings (median and mean): how much structure there is for any method to find (1 - this).
- On the non-prism buildings of the 300 generator-test footprints: the own-building IoU of **P1** against the real building, next to the box's. Does the imitation
  policy beat a box at predicting its real building?

**Prediction, stated in advance.** The Amendment 1 diagnostics (300 footprints) had the box closer than the real building on 49% and tied on 38% (all ties are prisms), so
among the 62% non-prisms the box is closer on about 79% and the real building on about 21%. The median gap among non-prisms is therefore expected to be **negative** and
T-NP to return NO SIGNAL. This is a prediction from the earlier diagnostics, not a result; the test is run because that diagnostic mixed prisms and non-prisms and did not
use the registered distances' ties and the full remainder.

**Stop rule.** NO SIGNAL closes the closeness win condition on this representation, and no training is run. After SIGNAL and its confirmation, stop for the owner: the
next step would be a new pre-registration for training, with the findability AUC read first.
