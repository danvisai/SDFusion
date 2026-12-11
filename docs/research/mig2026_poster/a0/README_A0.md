# A0 poster board - MIG 2026

**Build:** `bash build_a0.sh` (needs `module load texlive/20220321`; uses `tikzposter`).
**Output:** `a0_poster.pdf` - 1 page, A0 portrait (841 x 1189 mm), ~19 mm clear at the bottom.

This is the companion to the 2-page submission in `../mig2026_poster.tex`. The abstract is
deliberately narrow - one representation, one results table - because the project's own novelty
assessment says the broad "generator with diffusion, SDFs, procedural details and editing" framing
is not publishable. The board is the other surface: no page limit, a walk-up audience, so the
detail, editing and appearance pipelines live here instead.

## Layout

| Column | Blocks |
|---|---|
| 1 | The problem · The representation · Recovery · How we got here and what is next |
| 2 | Generation (results table) · Editing: one operation space · Data and how arms are scored |
| 3 | Detail: composed not synthesized · End to end · Town scale |

## Figures and where they came from

| File | Source |
|---|---|
| `fig_ladder.png` | `outputs/height_map_generator/montage_2026-08-28_representative.png`, cols 0/1/3/5 |
| `fig_heightmap.png` | `docs/research/first_draft/assets/prog_representative.png` |
| `fig_program.png` | `assets/prog_iso_crop.png`, whitespace auto-trimmed |
| `sculpt.png` | `outputs/sculpt_flows/flows_20260710T213819Z.png` |
| `facade.png` | `outputs/part_set_refiner/facade_shape_to_arch_sheet.png` |
| `elements.png` | `outputs/element_library_v1/montage_dome.png`, first two rows |
| `bake.png` | `outputs/coherent_add_bake/balcony_sheet.png` |
| `pipe.png` | `outputs/eval_visual/pipeline_20260715T202857Z.png`, stages 1-8 |
| `fig_teaser.png`, `fig_site.png`, `town_hero.png` | OSM town demo and the Showcase renders |

## Labels

Every panel label is now set in LaTeX, not baked into the image, so it scales with the poster and
prints legibly at A0. The `\gridlabels{n}{...}` macro lays a row of n evenly spaced captions over an
n-column image grid; it needs the `array` package, which the preamble loads.

Source montages were re-cropped to strip their own small captions before being placed:

| Panel | What was stripped | Where the text now lives |
|---|---|---|
| `fig_ladder` | nothing (was already clean) | 4 column labels above the strip |
| `fig_heightmap` | the column header row | 4 column labels above the figure |
| `pipe_a` / `pipe_b` | all 8 stage captions | two 4-label rows, one above each image row |
| `elements` | sheet title and 12 per-instance class labels | block caption |
| `facade_a` / `facade_b` | INPUT / type labels | a label row plus one line under each pair |
| `bake` | sheet title and the 8 per-view labels | one line under the strip |
| `town_iso` | panel title, and the footprint map whose legend was unreadable at any size | block caption |

If you add a panel, follow the same rule: crop the baked text off, then set it with `\gridlabels`.

## Before you print

1. **Margins.** All three columns currently clear the bottom edge by 18-22 mm. Check this after any
   edit - `python` + PyMuPDF, or just look at the rendered page. tikzposter will happily run a
   column off the page without a single LaTeX warning, which is how three earlier drafts of this
   board came out broken.
2. **No QR code or contact block.** Worth adding if you want people to reach the repo.
3. `facade_c.png` (tall at ground -> door) and `town_plan.png` (overcast plan view) are built and
   unused - drop either back in if you free up space.

## Honesty notes carried onto the board

- The recovery numbers (0.9826 / 0.9981) are labelled as *recovery* - the fitter sees the target.
  The generated result is the 0.8948 row. The table groups them under separate headings.
- The detail block states plainly that detail is the least settled part of the system and that the
  composition-versus-monolith comparison lost its pre-registered gate on detail realism.
- "Next" names the two things that are not done: wiring generated programs through the service, and
  measuring edit locality.
