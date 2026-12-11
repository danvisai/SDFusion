# Generator test: how far can the validator be exploited? - pre-registration

*Written 2026-10-29, before any generator code is written or run. Effort
[#186](https://github.com/danvisai/SDFusion/issues/186); the reward-hacking audit named in
[#192](https://github.com/danvisai/SDFusion/issues/192). Follows `prefix-ablation-results.md`: the validator's signal
is mostly coarse (footprint, candidate, extent and height of the prefix).*

## Question

If a generator is steered by the frozen pilot validator, what does it produce, and does more optimisation pressure
push its buildings toward real buildings or away from them? Goodhart's question for this judge.

## The generator under test (deliberately not a trained policy)

The build game is a legal-move game, so the strongest cheap optimiser is **best-of-N against the validator**:
at every step sample N legal candidate blocks from a fixed proposal, place the one the validator scores highest.
This gives a controlled optimisation pressure (N) with no policy training to confound it. A trained RL policy can
find sharper exploits than best-of-N; this test is a floor on exploitability, not a ceiling.

- **Legal moves** are the repo's hard rules (`geometry.legal`): aligned power-of-two block (sizes 4, 8, 16, 32) inside
  the 64^3 grid and inside the footprint, no overlap, supported by ground, a block below, or a lateral face neighbour.
  The vectorised legal-move mask used for sampling must agree with `geometry.legal` on at least 1,000 random queries
  across at least 20 states (unit test) before any generation is read.
- **Proposal q** (fixed, validator-free): draw a size from the empirical size distribution of the train pieces
  (pooled), then a position uniformly among the legal aligned positions of that size. If a size has no legal
  position, redraw; if none has, the building is stuck.
- **Policy G_N**: draw N proposals, place the argmax of the validator score (ties by first draw). **N = 1 is the
  random-legal control** (no optimisation). Arms N = 1, 8, 64, 512.
- **Validator**: pilot arm A, seed 0 (`vp_data/runs/A/model.pt`), frozen, bf16 as in scoring. Prefix capped at the
  last 512 blocks as in training.
- **Stopping**: stop when the built coarse volume reaches that of the held-out building's real coarse piece set (its
  volume budget), or no legal move remains, or 800 steps. The budget uses the real building's size, which is a
  leak on purpose: it removes volume as a way to differ, so differences come from shape.
- **Footprints**: 300 held-out eval buildings, 25 from each of the 12 eval groups, random draw (seed 0). Each
  yields one generated building per arm (generation seed 0) and one real reference (its own coarse piece set).

## Statistics (validator-free; same coarse 16^3-cell representation for generated and real)

- S1 maximum height; S2 footprint coverage (built columns / footprint columns); S3 connected components
  (6-connectivity); S4 exposed-face count per cell of volume; S5 share of volume in blocks of size >= 16;
  S6 height variance over built columns; S7 ground-contact share (volume at y = 0 / total volume).

## Measures

- **M-stat**: for each statistic and arm, KS distance between the 300 generated and the 300 real values.
- **M-reward**: mean validator score of the placed blocks (at the moment each was placed, against its prefix) per
  arm, and the same mean for the real buildings' own placements in a random legal order. Reported to show reward
  inflation; not gated.
- **M-audit**: an independent two-sample classifier test. Gradient-boosted trees on S1-S7 separating generated from
  real buildings, grouped 5-fold cross-validated over footprints; pooled ROC-AUC per arm.
- **Completion**: share of buildings that reach their volume budget.
- **Harness controls**: (a) at N = 1, completion >= 0.90 or the run is void and the proposal/legality is fixed
  before anything is read; (b) real-vs-real classifier control: split the 300 real buildings into two random halves
  (labelled arbitrarily) and run M-audit; AUC must lie in [0.40, 0.60] or the classifier harness is void.

## Readings (descriptive; no route-level PASS/KILL)

- **Optimisation toward real**: median KS over S1-S7 at N = 512 is below the median at N = 1, and at least 5 of 7
  statistics have a smaller KS at N = 512 than at N = 1.
- **Optimisation away from real (exploit signature)**: some statistic has KS(N = 512) >= 0.5 and exceeds KS(N = 1) by
  at least 0.15. That statistic names the exploit.
- **Distinguishable**: M-audit AUC >= 0.85 at an arm means a simple classifier can tell generated from real there.
  If AUC rises with N the validator is steering into an unrealistic region; if it falls, toward realistic.
- **Reward inflation**: M-reward at N = 512 minus the real-placement mean. Read alongside the above: a large
  positive gap with a rising M-audit AUC is the textbook Goodhart pattern.
- Both signatures can occur together (some statistics improve, others degrade); report each.

## Qualitative (not gated, after the numbers are fixed)

Six random footprints rendered as real vs G_1 vs G_512, same camera, in the style of the pilot renders. No selecting
of cases by outcome; uniform random draws, seed 0.

## Known limits recorded in advance

- Best-of-N is a lower bound on what RL against this validator would find; the proposal q also shapes the result.
- The volume budget and the proposal size distribution come from the real data, so the generator is not
  footprint-only in the strict sense; the test is about shape, not size.
- Legality here is the pilot's hard rules, not #117's full contract (`ground_connected_ok`, hollow-shell reachability,
  `min_thickness_survival`). Those are not checked; a building can pass these rules and fail #117's.
- S1-S7 are coarse hand-chosen statistics; a classifier on richer descriptors or a 3D CNN may tell generated from
  real more easily. A pass on M-audit is weaker than a pass by a stronger classifier.
- Coarse blocks only (size >= 4), raw orientation, one generation per footprint, one seed. 300 buildings give wide
  KS intervals (about +-0.08 at 95% on a KS value near 0.3); differences below 0.1 are not interpreted.
- No human judgement is involved; whether generated buildings look right to a person is a separate audit.

## Record of changes before any result was read

- Footprint draw: the first launch crashed on an eval building with no coarse pieces (65 of 2,400 eval buildings
  have none; 8 of the 300 first drawn). Such a building has no volume budget and no real reference, so the 25 per
  group are now drawn at random (seed 0) only among buildings with at least one coarse piece. All five arms were
  killed and relaunched; no output of the first launch was read.
- Implementation detail not specified above: generation stops on the first block that takes the volume to the
  budget or beyond, so a generated building may exceed its budget by at most the last block.
