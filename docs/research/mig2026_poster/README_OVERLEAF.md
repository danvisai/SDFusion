# Generative Towns - MIG 2026 poster, review copy

**Main file:** `mig2026_poster.tex`  ·  **Compiler:** pdfLaTeX  ·  **Bibliography:** BibTeX (`refs.bib`)

Motion, Interaction and Games 2026 (Charleston SC, 11-13 Dec 2026), poster track.
Submission deadline **17 Oct 2026, 23:59 AoE**, via EasyChair (`conf=mig2026`).

## What the poster argues

A footprint-conditioned pipeline whose generated output is a short, typed, **editable** carving
program (`Layer`, `Ramp`, `CutRoof`) over a height field, compiled deterministically into a
watertight solid. Headline results, all on the same 411 held-out real buildings that genuinely
require carving:

- the representation reproduces ground truth at **3D IoU 0.9826** within four operations
  (0.9981 within sixteen), improving on the footprint envelope for 411 of 411 buildings;
- the learned footprint-to-program generator reaches `extra` **0.0603** at **3D IoU 0.8948**,
  against 1-NN retrieval over 34,909 real buildings at 0.1031 / 0.8355 and a plain extrusion at
  0.2308 / 0.8125, degenerating on 2.7% of buildings where retrieval degenerates on 15.8%;
- the pipeline runs at town scale: an OpenStreetMap tile becomes 62 buildings, no manual modelling.

## Hard constraints from the call for posters

- **Max 2 pages excluding references.** The body ends on page 2; references sit on page 3.
  **Page 2 has zero slack** - adding a sentence anywhere pushes body text onto page 3 and breaks
  the limit. If you add something, cut something of similar length; the cheapest line to buy back
  is a figure caption.
- `sigconf` formatting, hence `acmart`. `nonacm` is deliberate: posters are not published in the MIG
  proceedings or the ACM DL, and the option drops the copyright block, which buys about a quarter
  page the layout needs.
- Single-blind: author names, affiliations and an email stay in the PDF.

## Checking the page limit after an edit

The last sentence of the body carries `\label{bodyend}`. After recompiling:

```
grep bodyend mig2026_poster.aux     # the page number at the end must be 2
```

If Overleaf's `acmart` is newer than the one this was built against (TeX Live 2022) the layout can
drift by a line or two. Shorten a figure caption to recover it. Do not shrink the table below
`\footnotesize`.

## Reviewing notes

- **Recovery vs generation** is the distinction to hold onto: 0.9826 / 0.9981 are *recovery*
  numbers, where a constrained beam search fits a program to a real building it can see. The
  *generated* result, from the footprint alone, is the 0.8948 row. Table 1 groups them under
  separate headings on purpose.
- Table 1 is the 411 carve-needing buildings. The 303 already-flat held-out buildings are reported
  separately and never pooled, because a no-op majority flatters every aggregate.
- The Phase A and Phase B figures in "Results, Phases and iterations" are historical, from smaller populations, and
  are quoted as the path taken rather than as rows in Table 1.
- Every number traces to a committed experiment record; `NOTES.md` in the source repository has the
  full claim-to-source table, plus the open questions for the author (contact email, co-authors, and
  whether to flag the Phase A results as previously published in the Dec 2025 M.S. thesis).

## Figures

Four are in the submission, all real pipeline output. Three more ship in `figures/` and are held for
the A0 poster: `fig_c1_sdedit.png` (the SDEdit transform ladder), `fig_program.png` (isometric
program recovery), `fig_a2_pair.png` (the latent-set arm).
