# MIG 2026 poster submission - notes

Build: `bash build.sh` (needs `module load texlive/20220321` on Gilbreth; acmart is in that module).
Output: `mig2026_poster.pdf` - **body on pages 1-2, references on page 3.**

**Framing (revised 2026-10-05).** The poster leads with the pipeline and what it produces: a typed,
editable `Layer`/`Ramp`/`CutRoof` carving program over a height field, the results it reaches, and
the renders. The earlier negative-results framing ("The Extrusion Beats the Model") is retired; that draft is
kept beside this one as `variant_negative_framing.tex.bak` (nothing here is committed yet, so it
would otherwise be lost). Limits are still stated where they are
load-bearing - what is recovered vs generated, what is served vs measured - but they are not the
headline.

## Supervisor revision (2026-10-08)

Abstract is IMRAD (background, objective, methods, results, conclusion). Introduction is context,
objectives, outline (no "Contributions"). Related work is grouped by system family with a gap and
purpose paragraph. Method explains the goal and outcome of data, representation, realization and
scoring. "How we got here" is merged into Results as "Phases and iterations", and "Status and next
steps" is now "Discussion and future work". Fig. 1 moved next to Results. The CCS block was dropped
to keep the body on 2 pages, and the citation list was cut to the key papers.

## The methods behind this poster

`methods/` holds one directory per research approach (m1 to m11) plus shared data, each with the
approach, data inputs, algorithm, outputs, what worked and what did not, and a `verify.sh`. This
poster reports only m5's results and cites the others as Phases A to C. Start at `methods/README.md`;
the latest verification run, including a live reproduction of Table 1, is `methods/VERIFICATION.md`.

## The call, and how this file complies

From <https://mig.siggraph.org/2026/posters.htm>, checked 2026-10-02.

| Requirement | Status |
|---|---|
| "no more than 2 pages in length, excluding references" | ✅ body ends on p.2, refs on p.3. Verified via the `\label{bodyend}` anchor: `grep bodyend mig2026_poster.aux` must report page 2. |
| "SIGGRAPH formatting guidelines (sigconf)" | ✅ `\documentclass[sigconf, nonacm, 9pt]{acmart}` |
| Single-blind, "full author names and affiliations" | ✅ name, institution, email in the PDF. Not anonymised. |
| Submit via EasyChair | <https://easychair.org/conferences/?conf=mig2026> |
| Deadline | **17 Oct 2026, 23:59 AoE.** ⚠️ The posters page prints "October 17, 2025" - stale year, since MIG 2026 runs 11-13 Dec 2026. Confirm with `posters2026@mig.siggraph.org` if you want certainty. |
| Non-archival (not in proceedings or the ACM DL) | why `nonacm` is set; it also buys about a quarter page |
| Physical poster | A0, plus a two-minute Fast Forward pitch; one author must attend |

## Before you submit

1. **Email** is `dsimhadr@purdue.edu`.
2. **Co-authors / advisor** - only you are listed; add `\author` blocks as needed.
3. **Prior publication.** The CFP accepts previously published work *if the venue is identified*.
   The Phase A Chamfer numbers in "Results > Phases and iterations" come from the Dec 2025 M.S. thesis. One
   sentence naming it closes this off.

## The A0 board is a separate artifact

`a0/` holds the physical poster: `a0_poster.tex` (tikzposter, A0 portrait), `build_a0.sh`,
`README_A0.md` and its own `figures/`. The 2-page abstract stays narrow on purpose; the board is
where the detail composition, editing/make-it-architecture, texture bake, end-to-end pipeline and
town renders appear. See `a0/README_A0.md` for the layout, figure provenance and the rough edges to
fix before printing.

## Image spots

All four are real pipeline output, not mock-ups.

| Spot | File | Built from | Shows |
|---|---|---|---|
| IMG 1 (Fig. 1, full width, top of p.2, directly above Results) | `fig_ladder.png` | `outputs/height_map_generator/montage_2026-08-28_representative.png`, columns 0/1/3/5 of one row | real building, footprint extrusion, 1-NN retrieval, ours - the voxel arm comparison |
| IMG 2 (Fig. 2) | `fig_heightmap.png` | `docs/research/first_draft/assets/prog_representative.png`, header + 2 rows | the voxel-style height-field view: footprint, GT height field, recovered field, residual, with the recovered operation string |
| IMG 3 (Fig. 3 left) | `fig_teaser.png` | `assets/osm_town_demo_big.png` | OSM tile → 62-building generated town |
| IMG 4 (Fig. 3 right) | `fig_site.png` | `docs/wayfinding/bitmagic-inspired-town-experience/comparison-set/showcase_site_clear_oblique.png` | compiled solids with deterministic site context |

**Reserve, for the A0 poster** (cut for space, already in `figures/`):
`fig_c1_sdedit.png` (the SDEdit transform ladder), `fig_program.png` (isometric program recovery),
`fig_a2_pair.png` (the latent-set arm's outputs).

⚠️ **Do not** use `execution/artifacts/183_arm3_montages/` for a results figure - arm 3 is the
drop-region control and took a KILL on the BuildingWorld gate. The montage that matches Table 1 is
the `montage_2026-08-28_*` set, which is the #127 run the owner accepted on 2026-08-28.

Worth regenerating before the A0 print: a wider, higher-resolution version of IMG 1 with more rows,
and a carving-trace strip from `outputs/carving_trace_demo/` showing one operation highlighted -
that one sells editability better than any static render.

## Where every number comes from

| Claim in the paper | Source |
|---|---|
| Table 1, rows: extrusion, mean roof, 1-NN, height map CE+median | `docs/wayfinding/solid-first-subtractive-modeling/127-height-map-generator.md`, "The arms - carve-needing subset, n=411" |
| Table 1, rows: program recovery K=4 / K=16, codec ceiling, and the 100% beats-envelope figures | `docs/wayfinding/solid-first-subtractive-modeling/10-program-recovery.md`, "Results - like-for-like on the 411" |
| fused through the fitter: `extra` 0.0807, degeneration 0.0049 | `docs/PROJECT_STATE.md` and `docs/INTEGRATION_STATE.md` (#155 `fit_decode`). `missing` 0.0280, 3D IoU 0.8897 and beats-envelope 100% were measured on 2026-12-14 with `--median_decode --fit_decode`, which also reproduces 0.0807 / 0.0049. |
| 303 already-flat buildings return the extrusion exactly | `127-height-map-generator.md`, "On the 303 already-flat buildings…" |
| split 26,064 / 2,592 / 7,120; 35,776-building corpus | `153-stratified-split.md`, `docs/PROJECT_STATE.md` |
| Phase A Chamfer 0.3313 → 0.1068 | thesis `docs/research/GenerativeTowns2.pdf` ch. 4 Table 4.1, via `first_draft/outline.tex` |
| Phase B footprint IoU 0.30 → 0.61 at n=27 (transform vs noise) | `.scratch/transform-composition-proof/` tickets 09/12; `docs/adr/0003-two-claim-thesis.md` |
| dense-grid and latent-set routes converge despite 19× parameter gap | `docs/wayfinding/crisp-massing-vecset/a2-pair-result.md` (947M → 0.601, 49.4M → 0.611) |
| served / measured-but-not-wired status | `docs/PROJECT_STATE.md`, `docs/INTEGRATION_STATE.md` |

## References

27 entries, all drawn from the project's own verified survey
(`docs/research/SDFUSION_RELATED_WORK.md`, `docs/wayfinding/solid-first-subtractive-modeling/NOVELTY_SURVEY.md`,
`docs/research/novelty-assessment-2026-08-28.md`), whose stated source policy is original papers,
author project pages, official repositories, datasets or specifications. They are grouped in
`refs.bib` by role: procedural/grammar modelling, learned building and city generation, executable
shape programs, latent implicit generation, data and standards, evaluation methodology, and
application context. References do not count toward the 2-page limit, so the bibliography sits on
page 3.

⚠️ **Three entries have no author list**: `buildingblock2025`, `buildinggym2023`, `procgs2025`.
The survey records them by title, arXiv ID and venue but not by author, and I did not want to invent
names, so each carries a `key` field and prints title-first. Fill the authors in before submitting if
you can look them up - they are the closest contemporary systems and a reviewer in this area may
recognise them.

Four works the survey positions against are deliberately **not** cited, because I could not verify
their author lists or confirm the records independently: CityGenAgent (arXiv:2602.05362), CoMa
(arXiv:2601.08464), DVD (arXiv:2605.07971) and ShellMaker (arXiv:2606.31680). All four are 2026
papers and all are relevant to the editable-program framing; if you have the bibliographic details,
they belong in the Related work paragraph.

## Things a reviewer may fairly push on

- **Recovery vs generation.** 0.9826 and 0.9981 are *recovery* numbers: the fitter sees the target.
  The paper labels this in the table, the caption and the text, and the generation row (0.8948) is
  the honest learned result. Keep that distinction if you edit the wording.
- **Populations.** Table 1 is the 411 carve-needing subset; the 303 already-flat buildings are
  reported separately and never pooled. Phase A/B numbers in "Results > Phases and iterations" come from different,
  smaller populations and are quoted as history, not as rows in Table 1.
- **What is not claimed.** No end-to-end editable generation, no measured edit locality, no
  BuildingWorld-scale training result. "Status and next steps" says so directly - edit locality in
  particular is named as the real test, and our own proxy has not passed it.

## Layout is at zero slack

Page 2 is exactly full. Adding a sentence anywhere pushes body text onto page 3 and breaks the
2-page limit, so if you add something, cut something of similar length. The cheapest line to buy
back is a figure caption. Re-check after any edit:

```bash
bash build.sh && grep bodyend mig2026_poster.aux    # must say page 2
```
