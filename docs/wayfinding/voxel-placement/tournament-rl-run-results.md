# Tournament RL training run (arm T-A) - what it produced

*Written 2026-12-06 from `vp_data/tournament_rl/TA/` (train log and run script) against `tournament-rl-run-preregistration.md` (Amendment 3). The run itself
happened on 2026-11-19 to 11-20 in another session; this note only reads its log. The final scoring (W1, W1b, W3) was **not run**, so there is no registered verdict beyond the T0 gate. A repeat of this run was scored in `tournament-rl-live-results.md` (W1 pass, W3b collapse).*

## What ran

Start policy P1, closeness reward (best 16^3 IoU against 50 aligned train buildings), 4 train footprints x 16 agents per iteration, PPO clip 0.2, lr 3e-5, seed 0.
It stopped at the 8-hour wall-clock cap after **26 logged iterations (-1 to 25)**, 29,313 s, about 19 minutes per iteration (the registration expected about 10 and about 48 iterations).
Output: `vp_data/tournament_rl/TA/model.pt` and `train_log.jsonl` (copied to `tournament-run/`). Nothing else was produced: no scoring file, no results note.

## Gate T0 (it learned): FAIL as registered

Mean group-mean R of the last 5 iterations 0.7838, against the untouched P1's 0.7868 (iteration -1, 64 fresh episodes) plus 0.02 = 0.8068. It misses by 0.023.
The per-iteration number is noisy: each iteration uses different train footprints, and it swings between 0.69 and 0.90 from one iteration to the next, with no trend.

## What else the log shows (descriptive, not gated)

| | iter -1 (P1) | iters 0 to 4 | iters 21 to 25 |
|---|---|---|---|
| mean group R, training footprints | 0.787 | 0.767 | 0.784 |
| watch R, 3 held-out footprints (no gradient) | not recorded | 0.768 | 0.827 |
| within-group spread of R | 0.043 | 0.074 | 0.032 |
| KL to P1 | 0 | 0.02 | 0.28 |
| mean block size (cells) | 1.09 | 1.09 | 1.04 |
| median height reached (cells) | 12.4 | 8.9 | 8.4 |

- The held-out watch score rises from 0.77 to 0.83, but it covers three buildings and the P1 level before training was never logged for them, so it does not show learning.
- Policy drift is real and growing: KL to P1 reaches 0.27 to 0.36 by the end and the block size shrinks (1.09 to 1.04), while the reward on the training footprints does not move.
- The within-group spread of R falls (0.043, 0.074 early, then 0.013 to 0.035 late), which is what the registration expected before a collapse toward a single shape. Whether the policy moved toward the extruded box (the registration's stated expectation) was not measured.
- Completion (reaching the volume budget) swings 0.44 to 1.00 with no trend.

## Reading

The closeness reward moved the policy (KL to P1 up, spread down) without raising its reward on the footprints it trained on. That matches the earlier route verdict, NO SIGNAL: CLOSENESS ROUTE CLOSED.
It does not settle whether W1, W1b or W3 would pass, because the final scoring on the 300 generator-test footprints was never run.

## Not done, and what it would need

Final scoring as registered (300 footprints, pool 512, area rule, one sample per footprint, no checkpoint selection) and the iteration-(-1) watch baseline. Both need a go.
One seed, 26 iterations, one arm, no human rating. The checkpoint is the final one; no checkpoint was selected.
