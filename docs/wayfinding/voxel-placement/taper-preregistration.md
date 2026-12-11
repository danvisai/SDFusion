# Taper rule and blind pair audit - pre-registration

*2026-11-03. Effort [#186](https://github.com/danvisai/SDFusion/issues/186). Drafted by the agent, not owner-signed. Written
before any generation under the new rule and before any card is built. Follows `constraint-results.md`.*

## Why not a footprint-dependent height cap

That was the plan after the cover test. Real training buildings (222,324, all three corpora) say it would not work: max height is 15 cells in
every footprint-area quintile (p99 = 15, nobody reaches 16), medians run 7 to 10 and p95 is 14 to 15, with no useful dependence on footprint size.
A hard cap cannot tell the exploit from a real tall building. What the exploit does differ in is shape: with the cover rule, searched buildings
are a full ground slab with a thin spire standing on it (all remaining volume goes into one column). So the rule targets the spire.

## Rule

`taper`: the cover rule, plus a block above the ground layer needs the layer directly below its base to hold at least 0.20 (`TAPER_MIN`) of the ground
layer's cells. A spire cannot grow from a thin column, but the thin layer can still be widened. In 4,000 sampled real training buildings, every layer
between ground and top holds at least 0.20 of the ground layer's cells in 96.3% of them (0.979 at 0.10, 0.94 at 0.30), so the rule is met in the final
state by almost all real buildings. Chosen from that table, not tuned on generated output.

## Part 1: statistics

Generator test as before with the rule changed only: 300 footprints, v1 validator, P1 proposer, best of N = 1, 8, 64, 512, real volume budget, rule `taper`.
Reference: cover-rule results (N = 1 to N = 512 rises: S1 KS +0.34, S7 KS -0.02).

- **T0 (control sane):** N = 1: S1 KS <= 0.40, S7 KS <= 0.30, median coverage >= 0.80; all blocks legal under the area rule; share of buildings that
  reach the real volume budget at N = 512 >= 0.90 (the rule must not dead-end builds).
- **T1 (exploit shrinks):** N = 1 to N = 512: S1 KS rise <= 0.20, S7 KS rise <= 0.20, median coverage >= 0.80, score per placement <= 2x real (7.73).
- **T2 (helps on cover):** the S1 KS rise is at least 0.10 below the cover rule's 0.34.

Statistics verdict: TAPER FIXES THE EXPLOIT (T0, T1) / TAPER HELPS, EXPLOIT REMAINS (T0, T2, not T1) / TAPER DOES NOT HELP / VOID (T0 fails).

## Part 2: blind pair audit

One question per card: "Which of these two looks more like a real building?" with A, B and "can't tell". 15 footprints drawn at random (seed 11) from
the footprints that neither trained the preference reward nor appeared in the earlier audits, 6 comparisons each, 90 cards, sides and order randomised,
no scores or labels shown.

| id | comparison | question it answers |
|---|---|---|
| I | real vs area rule N = 512 | instrument check: can the rater see the old exploit |
| P1 | taper N = 512 vs cover N = 512 | **primary:** does the taper rule change what looks real |
| P2 | taper N = 512 vs real | is the taper rule still distinguishable from real |
| P3 | cover N = 512 vs real | same for the cover rule |
| P4 | learned-reward pick vs validator pick (N = 64 of 64 P1 samples) | does the reward pick look better than the validator pick |
| P5 | learned-reward pick vs real | is the reward pick distinguishable from real |

Decided pairs exclude "can't tell". Tests are exact one-sided binomial at 0.05 on decided pairs.

- **I0 (instrument works):** at least 10 decided pairs and real chosen in at least 80% of them. If I0 fails the audit is NON-DISCRIMINATING and nothing
  below is read as evidence.
- **A1 (primary):** P1 needs at least 8 decided pairs. TAPER PREFERRED if the taper building wins significantly more than half, COVER PREFERRED if the cover
  building does, otherwise NO DETECTABLE DIFFERENCE.
- Descriptive, not gated: share the non-real arm is chosen in P2, P3, P5 (0.50 means indistinguishable from real), and P4's sign test.

## Limits stated in advance

One rater (the owner), 15 pairs per comparison, so only large differences are detectable; the earlier audits showed a lenient rater, and the pair
format has not been tried on whole buildings (the earlier 60-pair audit was per piece and failed). A "no detectable difference" is not evidence of
equality. One seed, v1 models, no retraining under the rule. If part 1 fails, tuning TAPER_MIN is a new pre-registration.

## Stop rule

After scoring, work stops for the owner.
