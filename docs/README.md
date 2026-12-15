# Documentation directory

Start with the first four rows. Everything else is the evidence behind them.

| Read | Where | What it is |
|---|---|---|
| **What the project is** | [`../README.md`](../README.md) | Overview, setup, where things are |
| **The research paper** | [`research/paper/gentowns.pdf`](research/paper/gentowns.pdf) | The approaches side by side. Source: [`research/paper/gentowns.tex`](research/paper/gentowns.tex), `refs.bib`, `figures/`, `supplementary/`, `analysis.py`, `build.sh` |
| **Detailed guide** | [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md) | Each component, how to run it, where its results are, known traps |
| **Current state** | [`PROJECT_STATE.md`](PROJECT_STATE.md), [`INTEGRATION_STATE.md`](INTEGRATION_STATE.md) | What is implemented, measured, served and open; how the code fits together |

## By folder

| Directory | Contents |
|---|---|
| [`../methods/<name>/README.md`](../methods/) | Per method: what it is, how to train and run it, its weights and data (12 folders) |
| [`../data/README.md`](../data/README.md) | The one common data file every method reads |
| [`../REPRODUCING.md`](../REPRODUCING.md) | Environment, third-party code, rebuilding the corpus |
| [`../CONTEXT.md`](../CONTEXT.md) | The thesis and the vocabulary used everywhere |
| [`research/paper/`](research/paper/) | The paper (LaTeX source, figures, supplementary video, PDF) |
| [`research/mig2026_poster/`](research/mig2026_poster/) | The poster (`mig2026_poster.pdf`, A0 version in `a0/`) and `methods/`: one write-up per approach (approach, data, algorithm, what worked, what failed) |
| [`research/`](research/) (notes) | Literature and design notes: `SDFUSION_RELATED_WORK.md`, `crisp-massing-literature.md`, `learned-3d-shape-editing-primer.md`, `voxel-diffusion-fill-mechanisms.md`, `voxelizing-generated-massing.md`, `voxel-placement-evidence-inventory.md`, `why-pair-training-does-not-carve.md`, `footprint-to-clean-building-diagnosis.md`, `bitmagic-world-builder-adoption.md` |
| [`professor_report/`](professor_report/) | A progress report with figures (`REPORT.pdf`, `.html`, `.md`) |
| [`adr/`](adr/) | Four architecture decisions: scale decomposition, experiment design, the two-claim thesis, the operating point |
| [`wayfinding/`](wayfinding/) | One dated record per question asked: the bar, the result. Topics below |
| [`gpu-performance/`](gpu-performance/) | GPU timing notes |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | The corpus sources (3DBAG, NRW, PLATEAU, BuildingWorld) and their licences |
| [`HYBRID_PIPELINE_PLAN.md`](HYBRID_PIPELINE_PLAN.md), [`SDFUSION_OUTPUT_IMPROVEMENT_AUDIT_2026-07-13.md`](SDFUSION_OUTPUT_IMPROVEMENT_AUDIT_2026-07-13.md) | Earlier plan and audit |
| [`SESSION-HANDOVER-2026-07-29.md`](SESSION-HANDOVER-2026-07-29.md), [`SESSION-HANDOVER-2026-08-03.md`](SESSION-HANDOVER-2026-08-03.md) | Dated hand-over notes |
| [`agents/`](agents/) | How issues are tracked and triaged (GitHub Issues) |
| [`../execution/artifacts/`](../execution/artifacts/) | The numerical evidence (JSON) the paper and results cite |
| [`../site/`](../site/) | The project page, with videos in `media/` and the paper PDF in `paper/` |

## `wayfinding/` topics

`voxel-placement` (94 records), `vecset-convergence` (40), `solid-first-subtractive-modeling` (25),
`massing-surface-fidelity` (20), `buildingworld-corpus` (20), `crisp-massing-vecset` (15), `latent-token-order` (12),
`whole-volume-voxel-transform` (10), `solid-massing-generation` (9), `crisp-massing-model` (8),
`diffusion-latent-accuracy` (5), `clean-structural-generation` (5), `footprint-town-demo` (4),
`clean-supervisor-demo` (3), `geometry-style-embeddings` (1).
