# Footprint-only voxel placement: evidence inventory

*Draft 2026-12-07 for the full report and the paper (ticket #212). Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Every row is taken from that study's own results note in
`docs/wayfinding/voxel-placement/`, quoting its registered verdict. The numbers have **not** been re-derived for this inventory; verify each against its note before the paper cites it.*

## The claim this report supports, and the claim it does not

**Supported framing.** The system generates a building from symbolic input only (footprint, volume budget, and in the main pipeline class, height and style), with no reference image
guiding the geometry. This inventory covers what was tried to make that work in the voxel-placement branch, including everything that failed.

**Not claimed.** That any of these routes produces buildings people prefer. No instrument in this record separated good buildings from bad ones to a human rater (rows 5, 12, 13), and the
strongest automatic measure (closeness to corpus buildings) is maximised by a plain extruded box (row 20).

## Reading the table

*Verdict* is the label the pre-registration assigned, not a judgment made afterwards. *Caveat* is the main thing a reader needs before trusting it. All studies are one seed and agent-run unless a
row says otherwise; thresholds were registered before scoring in every row, and amendments after results are noted where the note records them.

## A. The validator and what predicts a building (rows 1 to 6)

| # | Study (note) | Question | Registered verdict | Main numbers | Caveat |
|---|---|---|---|---|---|
| 1 | validator pilot | Does a per-piece validator beat simple baselines at telling a real next piece from a swapped one? | **PASS** (pilot gates, agent-drafted, not owner-signed) | Arm A: M1 AUC 0.822 against baseline B1 0.751; seed 1 within 0.0006 AUC | Pilot gates only. Not owner-signed. |
| 2 | prefix ablation | What does the validator read: height profile or layout? | **MIXED** | P1 0.79 (needs 0.85 for "height carries it", below 0.75 for "layout matters"): neither bar met | One seed. The note concludes the validator scores plausible placement statistics, not buildings. |
| 3 | contact ablation | Is the validator just detecting that pieces touch? | **NOT contact-driven** | Touch alone adds 0.058 over B0; retraining on masked input matters more than masking | Retraining confound is itself a finding. |
| 4 | corpus lookup | Can nearest-corpus-building lookup judge a partial building as well as the validator? | **Uninformative** (max AUC 0.503, bar 0.55) | Unconstrained, footprint-matched and volume-band lookups all fail | Says lookup is no better than chance here, not that the validator is good. |
| 5 | human audit | Does a person reject swapped pieces the validator rejects? | **FAIL** mechanically (H1 below 0.55), then **void as evidence** | 57 of 60 answered, every answer "yes", including the swaps the model scored lowest | One rater (the owner). The note reads it as: a single block is too small a unit for a person to judge. |
| 6 | height predictability | Is shape predictable from footprint and budget at all? | **PREDICTABLE**, narrowly and with a small effect | Gates cleared by 0.001 to 0.006; seed 1 misses I3 by 0.0001; 10x more data adds about 0.002 IoU | Passed by the 2-of-3 seeds rule. |

## B. Best-of-N search against the validator, and fixes (rows 7 to 11)

| # | Study | Question | Registered verdict | Main numbers | Caveat |
|---|---|---|---|---|---|
| 7 | generator test | How far can the validator be exploited by searching with it? | Harness controls pass; **exploit signature present** | At N = 512: height KS 0.70 to 0.98, validator score per placement 15.3 against 3.9 for real; a classifier separates every arm from real at AUC about 1.0, random placement included | The simple statistics move toward real and away at once. |
| 8 | reward mitigation | Do a novelty penalty or a ground-cell bonus stop the exploit? | A1, A3 **NO EFFECT OR WORSE**; B, C **PARTIAL** | Pre-registered rules at N = 512 | Four arms, one seed. |
| 9 | constraint (cover-first rule) | Does requiring footprint coverage first stop it? | **CONSTRAINT HELPS, EXPLOIT REMAINS** (C0, C2 pass, C1 fails) | N = 512 cover rule: height KS 0.50, ground-contact KS 0.04, coverage 1.00, score 7.69, against area rule 1.00, 0.77, 0.48, 15.34 | Fixes contact and coverage, not height. |
| 10 | taper rule | Does a taper rule fix height? | **TAPER HELPS, EXPLOIT REMAINS** (T0, T2 pass, T1 fails by 0.01) | Same 300 footprints | Missed the gate by 0.01. |
| 11 | scale | Does 9.6x more data change the validator, policy or exploit? | **SCALE DOES NOT HELP** | 229,296 train buildings against 24,000, same compute; the build worked mechanically (D0 pass) | Same compute budget; larger compute not tested. |

## C. Policy and reward training (rows 12 to 19)

| # | Study | Question | Registered verdict | Main numbers | Caveat |
|---|---|---|---|---|---|
| 12 | policy (P1, imitation) | Can an imitation policy propose good blocks, and does the validator then break them? | **REWARD EXPLOITED** (G1, G2 pass, G3 fails) | Held-out top-5 0.235 against 0.059 random (4.0x, bar 3x) | The policy fixes the proposals; letting the validator choose breaks them again. |
| 13 | reward training (RL) | Does RL on the validator reward learn? | **NOT TRAINED** (both arms; T0 failed) | RL-A mean z rise 0.27 against the +0.5 needed | By the rule nothing else is read as a verdict; data reported as description. |
| 14 | RL-building human audit | Do people see a difference in the RL buildings? | **NON-DISCRIMINATING** | A few footprints drive the "no" answers | One rater. |
| 15 | whole-building audit | Do people accept validator-searched whole buildings? | **HUMANS ACCEPT SEARCHED BUILDINGS** | Instrument check passed narrowly: A(real) 1.00, A(R0) 0.53 against bound 0.70 | The control was judged lenient. One rater, so acceptance is not discrimination. |
| 16 | preference model | Can a pairwise model learn the owner's picks? | **PREFERENCE MODEL LEARNS**, narrowly, on very little data | 85 of 134 pairs correct, accuracy 0.634 (Wilson 0.550 to 0.711), against 0.500 for the validator score alone | 134 pairs from 38 footprints. |
| 17 | preference search | Does best-of-N under that reward hold up? | **REWARD HOLDS UNDER SEARCH** (F0, F1, F2 pass), **with a built-in circularity** | 261 unseen footprints | The same rater's picks both trained and scored the reward. |
| 18 | policy diagnosis | Why does the imitation policy lose to a box? | **HARNESS DID NOT REPLICATE, nothing read** | Stochastic rollout moves about 0.04 between seeds; the tolerance was 0.03 | The note retracts an earlier overstated conclusion. |
| 19 | height conditioning | Does giving the policy a height profile fix the height error? | **CONDITIONING FIXES HEIGHTS** | Height error 1.75 to 1.13, own-IoU 0.771 to 0.871; still 1.7x the box's error and beats the box on 13.5% of buildings | "Beats the box" fails for both arms. |

## D. The tournament (rows 20 to 22)

| # | Study | Question | Registered verdict | Main numbers | Caveat |
|---|---|---|---|---|---|
| 20 | tournament Part 0 and Amendments | Is closeness to 50 aligned real buildings a usable reward? | Original **INSTRUMENT OK, TRAIN**, superseded by **COARSE GRID EXHAUSTED** and then **NO SIGNAL: CLOSENESS ROUTE CLOSED** | An extruded box scores R 0.872, above real buildings at 0.856 | The reward is maximised by a plain box. |
| 21 | tournament RL, first run | Did training raise R? | **T0 FAIL** (last-5 mean 0.784 against 0.807 needed); final scoring never run | Watch R 0.768 to 0.827; KL to P1 0.27 | The owner asked for the run despite the closed route. |
| 22 | tournament RL, live run | Does the trained policy beat P1 and stay diverse? | Registered: **WINS ONLY AS WELL AS A BOX**. Read without the box: **W1 pass, W3b FAIL (collapse)**; T0 failed by 0.008 and was **waived by the owner**; W2 **passes** (S1 KS rise -0.17, S7 +0.08, score 2.21 against a limit of 7.73) | Median R 0.848 against P1 0.765 (p = 5e-39); 16 samples per footprint differ by 0.067 against 0.477 among real buildings; completion 0.81 against 0.95 | Two runs, one arm. Details in `tournament-rl-live-results.md`. |

## What the record says as a whole

1. **Every optimisation against a learned or proxy reward found an exploit.** The validator is exploited by best-of-N (row 7); closeness is exploited by collapse to a typical building (rows 20 to 22).
   Constraints and rules reduce the exploit (rows 9, 10) but none removed it.
2. **A plain extruded box is a hard baseline.** It beats real buildings on the closeness reward (row 20) and beats the imitation policy on own-building IoU (row 19). Anything claiming quality has to be
   compared against it.
3. **No instrument separated good from bad for a person.** Both audits of generated buildings came back lenient or non-discriminating (rows 5, 14, 15), so the record has no validated measure of
   "looks like a building" beyond statistics.
4. **Process caveats a reviewer will find.** Agent-run, one seed, thresholds registered but several gates cleared or missed by tiny margins (rows 6, 10, 22), one human rater who is also the owner, a
   retracted conclusion (row 18), and in row 22 a gate waived by the owner and a scorer written after training.

## Not yet covered

- **The main SDFusion pipeline** (massing prior, SDEdit, part composer and detail; the June progress report in `docs/professor_report/REPORT.md` and the later efforts in `docs/PROJECT_STATE.md` and
  `docs/ISSUE_MAP.md`). Its headline claims (SDEdit sculpting beats generation from noise; composition and data breadth, not training length, are the levers) have not been checked against results notes.
- **The image-guided comparator** (the Hunyuan3D scripts). No results note was found. The paper cannot compare against it until one exists.
- **Related work.** Nothing here claims novelty; that is ticket #213.
