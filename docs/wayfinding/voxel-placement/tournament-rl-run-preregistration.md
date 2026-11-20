# Tournament RL training run (arm T-A, live) - pre-registration (Amendment 3)

*2026-11-19. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, owner go given in conversation: "go, start from P1 with plain closeness reward". Written before the
trainer's first real iteration; the trainer was smoke-tested for one iteration on a throwaway output (timing and plumbing only, nothing from it is used).*

## What changed against `tournament-preregistration.md`

Amendment 2 ended in **NO SIGNAL: CLOSENESS ROUTE CLOSED**, whose stop rule says no training is run. The owner has explicitly asked to run it anyway, to **watch agents compete and learn
over generations** (the earlier arena only replayed an imitation run). This note records that decision so the result is not read as a pass of the registered route.

- **Reward:** the original plain closeness R = max over the 50 aligned footprint-matched train buildings of the 16^3 IoU (Amendment 1's candidate distances are not used).
- **Start policy:** P1 (`vp_data/policy/model.pt`). **Arm:** T-A only (group-relative advantage, beta = 0). T-B and T-U are **not run**; no arm comparison is made.
- Everything else as registered: 4 train footprints x 16 agents per iteration, terminal reward, PPO clip 0.2, lr 3e-5, weight decay 0.01, gradient clip 1.0, 2 passes, minibatch 256, bf16, seed 0,
  pool 64 legal blocks, area rule, own-building exclusion for train footprints, 60 iterations, 8-hour cap.
- Measured in the smoke run: about 10 minutes per iteration (collection 4.5 min, update 5 min), so the cap is expected to stop the run at about 48 iterations. The iteration count reached is reported.
- **Watch group (new, no gradient):** each iteration, 6 extra agents play each of the three held-out footprints #4, #12, #13 (eval split, the arena's footprints). They are stepped in the same lockstep batch,
  produce no training step and never enter an advantage. Their R is displayed only. The live page is `rl.html`; data `rl_live.json`, `rl_gens.json`.

## Gates (as registered; one arm)

- **T0 (it learned):** mean group-mean R of the last 5 iterations >= the untouched P1's mean group-mean R on 64 fresh train episodes (iteration -1, before the first update) + 0.02.
- **Final scoring (after training, once, no checkpoint selection):** the 300 generator-test footprints, pool 512, area rule, one block drawn from the softmax, T = 1, one sample per footprint (the
  earlier arms' protocol). **W1:** median R above P1 by >= 0.02 with paired one-sided Wilcoxon p < 0.0167. **W1b:** median R above the extruded box by >= 0.02, p < 0.0167. **W3:** (a) near-copy share <= real share
  + 0.15, (b) within-footprint diversity >= 0.5 x the target-set diversity (60 footprints x 16 samples), (c) median R <= par + 0.05 (par = real buildings' median R). Median footprint coverage >= 0.80.
- **Not scored in this run:** W2's S1 to S8 KS and the validator score per placement (they need the frozen validator pipeline). The verdict is therefore **provisional**: it cannot be "WINS AND HOLDS", only
  the verdicts that W1, W1b and W3 decide. Verdict order as Amendment 1 D (NOT TRAINED / DOES NOT WIN / WINS ONLY AS WELL AS A BOX / ... ).

## Stated in advance (not gates)

- The box scores higher R than real buildings (0.872 against 0.856, Part 0) and P1 builds buildings with height error 1.75 against the box's 0.66. I expect the policy to **move towards the extruded box**: R rising
  towards 0.87, heights approaching the footprint-budget extrusion, within-group spread of R and the draw-to-draw diversity falling, and KL to P1 growing. The likeliest registered verdict is
  **WINS ONLY AS WELL AS A BOX**, or a W3(b) or W3(c) collapse flag. That would be the closeness reward doing what it is built to do, not a bug.
- T0 may pass with a small margin: the group-mean R of 64 episodes on fresh footprints is noisy (smoke baseline 0.787, group spread 0.04).
- The KL shown during an iteration is measured on the batch collected **before** that iteration's update, so it lags one iteration.

## Limits

One seed, about 48 iterations, one arm. The watch footprints are three buildings and cannot support a claim. The live view is a tool for the owner, not evidence. The real building is the coarse octree
version (about 70 to 77% of the fine volume). No human rated any output.

## Files

`scripts/voxel_placement/tournament_rl.py`, `test_tournament_rl.py`, `rl.html`. Outputs: `vp_data/tournament_rl/TA/` (`train_log.jsonl`, `model.pt`), live data in `vp_data/arena/`. The final scorer
(`analyze_tournament_rl.py`) is written during training and committed before any final scoring.

## Stop rule

After the final scoring, write the result, commit and stop for the owner.
