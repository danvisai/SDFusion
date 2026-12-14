# Verification record

Run on 2026-12-11 on `gilbreth-k048` (one A100 80GB), branch `research/methods-containerization` at `main` = `16b09cc`,
with the repaired `sdfusion` conda env (see Environment repair below). Reproduce with `bash methods/run_all.sh`.
A method passes when every listed module exits 0. `OK (skipped=N)` means N tests skipped themselves, usually because
a data file or checkpoint they probe is absent; those are not failures but they are not coverage either.

## Summary

| Method | Result | Tests run |
|---|---|---|
| m1-sdfusion-footprint-volume | **PASS** | 15 unit tests |
| m2-sdedit-transform | **PASS** | 38 unit tests + 2 script checks |
| m3-dense-grid-massing | **PASS** | 66 unit tests + 2 script checks, 2 blocked by purged artifacts |
| m4-vecset-a2-latent-set | **PASS** | 197 unit tests |
| m5-height-map-program | **PASS** | 625 unit tests |
| m6-retrieval-baselines | **PASS** | 89 unit tests |
| m7-detail-composition | **PASS** | 75 unit tests + 5 script checks, 1 blocked by purged artifacts |
| m8-buildingworld-corpus | **PASS** | 317 unit tests |
| m9-whole-volume-voxel | **PASS** | 88 unit tests |
| m10-voxel-placement | **PASS** | 85 unit tests |
| m11-town-pipeline | **PASS** | 0 unit tests + 2 script checks |

Total unit tests executed across methods: 1595 (m4 and m6 re-run some shared modules, so this double counts a few).

## End-to-end reproduction of the poster's Table 1 (live, not a unit test)

Command (from the repo root; about 1 minute on an A100):

```bash
env -u LD_PRELOAD -u LD_LIBRARY_PATH ./sdfusion/bin/python scripts/foundations/train_height_map_generator.py \
  --ckpt heightmap_ce=weights/massing-heightmap/heightmap_ce.pt --median_decode --montage 0 --out <file>.json
```

It loads the shipped checkpoint, the 714 pinned held-out buildings and the 34,909-building retrieval bank, and re-scores every arm.
Carve-needing subset, n = 411. **Every poster number reproduces exactly:**

| arm | missing | extra | degen. | 3D IoU | poster Table 1 |
|---|---|---|---|---|---|
| footprint extrusion | 0.0000 | 0.2308 | 0.0000 | 0.8125 | same |
| corpus mean roof | 0.0135 | 0.1369 | 0.0000 | 0.8640 | same |
| 1-NN retrieval (34,909) | 0.0257 | 0.1031 | 0.1582 | 0.8355 | same |
| height map CE + median | 0.0385 | 0.0603 | 0.0268 | 0.8948 | same |

The 303 already-flat buildings come back exactly as the extrusion for the height-map arms (missing 0, extra 0, IoU 1.0000), as the
poster states. The pre-registered bar reads: `heightmap_ce_median` **PASS**; the raw `heightmap_ce` and the mean roof NOT MET.
The recovery rows and the fused row are not recomputed by this command (their artifacts `program_recovery_714*.json` are tracked in `execution/artifacts/`; they were missing from the working tree when this run was made). The poster takes K=4 and K=16 from `10-program-recovery.md` (0.9826 / 0.9981, greedy K=16), and the harness prints an earlier K=16 variant from `127-height-map-generator.md` (0.9970 / extra 0.0030). Both are recorded; the poster's source is #10. To re-measure, rerun `scripts/foundations/recover_massing_programs.py` (CPU).

## Poster validity

- `bash build.sh` produces 3 pages; the `bodyend` anchor is on **page 2**; references on page 3 (CFP: 2 pages excluding references).
- 0 undefined citations or references; one 10.9 pt overfull hbox (cosmetic).
- Layout is at zero slack, as `NOTES.md` warns: enlarging Fig. 2 from 0.40 to 0.50 of the column pushes the body to page 3 (0.44 fits).
- Fig. 2 is small on the page (fine on the A0 board). Authors and affiliations are in the PDF (single-blind, per the CFP).
- Open items from `NOTES.md` still stand: three bibliography entries have no author list; confirm the EasyChair deadline year.

## Environment repair (done in this session)

`/scratch` purged cold files, so the conda env `sdfusion` was broken in ways that made tests fail for reasons unrelated to the code:

- `pymeshlab`, `fastapi`, `starlette`, `httpx`, `scikit-learn`, `tabulate`, `threadpoolctl` and about 200 other packages had missing files (some had lost every `__init__.py`).
- cuDNN lacked `libcudnn_ops.so.9`; `torch` lacked `torch.nn.attention.flex_attention` and about 900 other files.
- The interpreter's own standard library lacked modules (`_strptime`, `audioop`, encodings such as `cp1250`).

Repair: reinstalled the pinned versions with `--no-deps` into scratch directories and merged only the missing files (`cp -n`), plus restored missing
stdlib files from the system Python 3.9. No existing file was overwritten, with one exception that was fixed: an early `pip --target --upgrade`
replaced the whole `nvidia/` directory, which was restored from the pinned wheels. The env is shared by both worktrees. A clean rebuild from
`requirements-frozen.txt` is still the durable fix.

## Known gaps (not code bugs)

- **Purged trained artifacts (m3, m7):** `outputs/part_set_refiner/coherent_refiner.pth`, `outputs/fit_recipes_buildingnet/best_params.npz`, `outputs/detail_generator/detail_gen.pth`. Their tests cannot run until retrained.
- **542 tracked files** were missing from the old working tree (`legacy/archive_2026-07-10/**`, 100+ `docs/wayfinding/**/*.png`, `docs/professor_report/**`). They are intact in git; `git checkout origin/main -- <path>` restores them. They were not staged or committed as deletions.
- **Git object loss:** some local objects were lost (e.g. `995ce52`, `b63b056`, the `backup/cluster-2026-08-22` tip). The two prototype branches affected were squashed to their intact tip trees before pushing (old refs kept locally as `broken-history/*`); `backup/cluster-2026-08-22` was not pushed.
- Model-backed tests (`test_town_generate.py` without `--geometry-only`, `test_branches.py`, `test_sculpt_flows.py`) need the live service and were not run.
- m1 (Phase A) and m2's headline numbers come from the thesis and `.scratch` records; this session did not retrain or re-measure them.

## Per-method logs

### m1-sdfusion-footprint-volume

```
models.test_shape_codec                                        rc=0  Ran 15 tests in 71.073s  OK
```

### m2-sdedit-transform

```
scripts.eval.test_transform_vs_noise                           rc=0  Ran 7 tests in 0.003s  OK
scripts.eval.test_sculpt_strength_sweep                        rc=0  Ran 7 tests in 0.001s  OK
scripts.eval.test_two_afc_study                                rc=0  Ran 18 tests in 0.007s  OK
scripts.eval.test_analyze_two_afc                              rc=0  Ran 3 tests in 0.001s  OK
scripts.foundations.test_latent_corrector                      rc=0  Ran 3 tests in 4.472s  OK
scripts/server/test_sdedit_refine.py                           rc=0  [saved] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/sded
scripts/server/test_endpoint_sdedit.py                         rc=0    OK  verts=27434  faces=54619  glb_b64_len=1313884
```

### m3-dense-grid-massing

```
scripts.foundations.test_baseline_gate_eval                    rc=0  Ran 23 tests in 4.266s  OK (skipped=1)
scripts.foundations.test_sdf_smoothness                        rc=0  Ran 9 tests in 0.104s  OK (skipped=3)
scripts.eval.test_fid                                          rc=0  Ran 22 tests in 1.993s  OK
scripts.eval.test_measure_scale_spectrum                       rc=0  Ran 12 tests in 0.015s  OK
scripts/server/test_refine.py                                  rc=0  [save] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/refin
scripts/server/test_refine_displacement.py                     rc=0  [save] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/refin
MISSING-ARTIFACT scripts/foundations/test_interior_pull.py   (needs outputs/part_set_refiner/coherent_refiner.pth)
MISSING-ARTIFACT scripts/test_displacement_representation.py (needs outputs/fit_recipes_buildingnet/best_params.npz)
```

### m4-vecset-a2-latent-set

```
models.test_shape_codec                                        rc=0  Ran 15 tests in 71.578s  OK
models.test_token_alignment                                    rc=0  Ran 11 tests in 3.674s  OK
models.test_monolith_diffusion                                 rc=0  Ran 17 tests in 42.906s  OK
scripts.test_train_vecset_solidity                             rc=0  Ran 33 tests in 0.875s  OK
scripts.foundations.test_precompute_vecset_latents             rc=0  Ran 8 tests in 0.206s  OK
scripts.foundations.test_vecset_cohort                         rc=0  Ran 31 tests in 0.723s  OK
scripts.foundations.test_probe_surface_gradient_conflict       rc=0  Ran 7 tests in 0.356s  OK
scripts.foundations.test_probe_surface_loss_order              rc=0  Ran 4 tests in 0.315s  OK
scripts.foundations.test_run_aligned_retrain                   rc=0  Ran 10 tests in 0.001s  OK
scripts.foundations.test_summarize_issue92                     rc=0  Ran 5 tests in 0.001s  OK
scripts.foundations.test_analyze_issue93_strength_band         rc=0  Ran 2 tests in 0.000s  OK
scripts.foundations.test_dora_frozen_gate                      rc=0  Ran 9 tests in 1.089s  OK
scripts.foundations.test_seal_a2_source                        rc=0  Ran 16 tests in 0.414s  OK
scripts.foundations.test_train_monolith                        rc=0  Ran 6 tests in 2.348s  OK
scripts.foundations.test_generate_monolith_arm                 rc=0  Ran 2 tests in 0.000s  OK
scripts.foundations.test_diagnose_monolith_collapse            rc=0  Ran 5 tests in 0.000s  OK
scripts.foundations.test_build_monolith_pairs                  rc=0  Ran 16 tests in 0.044s  OK
```

### m5-height-map-program

```
scene.test_sdf_edit                                            rc=0  Ran 131 tests in 259.833s  OK
scripts.foundations.test_recover_massing_programs              rc=0  Ran 77 tests in 1.265s  OK
scripts.foundations.test_train_height_map_generator            rc=0  Ran 253 tests in 141.035s  OK
scripts.foundations.test_carving_trace                         rc=0  Ran 14 tests in 3.668s  OK
scripts.foundations.test_block_coordination_real_footprints    rc=0  Ran 23 tests in 900.414s  OK
scripts.foundations.test_guided_edit_completion_proxy          rc=0  Ran 19 tests in 0.284s  OK
scripts.foundations.test_eval_massing_arms                     rc=0  Ran 31 tests in 6.248s  OK
scripts.foundations.test_five_arm_scorecard                    rc=0  Ran 22 tests in 0.376s  OK
scripts.foundations.test_measure_scoring_optimum               rc=0  Ran 17 tests in 0.088s  OK
scripts.foundations.test_void_semantic_sample                  rc=0  Ran 27 tests in 0.046s  OK
scripts.foundations.test_human_eval_rubric                     rc=0  Ran 11 tests in 0.499s  OK
```

### m6-retrieval-baselines

```
scripts.foundations.test_eval_massing_arms                     rc=0  Ran 31 tests in 6.091s  OK
scripts.foundations.test_buildingworld_baseline                rc=0  Ran 35 tests in 0.787s  OK (skipped=1)
scripts.foundations.test_baseline_gate_eval                    rc=0  Ran 23 tests in 4.683s  OK (skipped=1)
```

### m7-detail-composition

```
scripts.server.test_element_retrieval_baseline                 rc=0  Ran 13 tests in 2.611s  OK
scripts.foundations.test_build_element_library                 rc=0  Ran 16 tests in 0.008s  OK
scripts.foundations.test_decide_c2_kill_gate                   rc=0  Ran 12 tests in 0.004s  OK
scripts.appearance.test_relief_displace                        rc=0  Ran 16 tests in 5.878s  OK
scene.test_surface_sampling                                    rc=0  Ran 18 tests in 1.936s  OK
scripts/server/test_facade_detail.py                           rc=0  [save] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/facad
scripts/server/test_landmarks.py                               rc=0  [save] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/landm
scripts/test_composer_detail.py                                rc=0  [saved] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/comp
scripts/test_diff_recipe.py                                    rc=0  =========================
scripts/server/test_coherent_add_bake.py                       rc=0    [saved] /scratch/gilbreth/dsimhadr/GenerativeTowns/SDFusion-methods/outputs/co
MISSING-ARTIFACT scripts/server/test_detail_generator.py (needs outputs/detail_generator/detail_gen.pth; retrain with scripts/train_detail_generator.py)
```

### m8-buildingworld-corpus

```
scripts.foundations.test_ingest_buildingworld                  rc=0  Ran 40 tests in 2.247s  OK
scripts.foundations.test_ingest_surfaces_buildingworld         rc=0  Ran 21 tests in 4.028s  OK
scripts.foundations.test_buildingworld_spatial_keys            rc=0  Ran 13 tests in 0.488s  OK
scripts.foundations.test_buildingworld_stratified_split        rc=0  Ran 23 tests in 0.171s  OK
scripts.foundations.test_assign_buildingworld_region_buckets   rc=0  Ran 8 tests in 0.002s  OK
scripts.foundations.test_dedup_buildingworld_geometric         rc=0  Ran 31 tests in 0.564s  OK
scripts.foundations.test_a2_buildingworld_bar                  rc=0  Ran 27 tests in 0.876s  OK
scripts.foundations.test_score_buildingworld_checkpoint        rc=0  Ran 1 test in 0.001s  OK
scripts.foundations.test_pilot_buildingworld_roof_families     rc=0  Ran 21 tests in 0.002s  OK
scripts.foundations.test_recover_program_labels_buildingworld  rc=0  Ran 16 tests in 0.240s  OK
scripts.foundations.test_stratified_split                      rc=0  Ran 13 tests in 1.561s  OK
scripts.foundations.test_frozen_corpus                         rc=0  Ran 19 tests in 6.515s  OK
scripts.foundations.test_corpus_ledger                         rc=0  Ran 17 tests in 0.095s  OK
scripts.foundations.test_source_provenance                     rc=0  Ran 22 tests in 0.002s  OK
scripts.foundations.test_data_sources                          rc=0  Ran 12 tests in 0.086s  OK
scripts.foundations.test_make_splits                           rc=0  Ran 10 tests in 0.043s  OK
scripts.foundations.test_concat_real_massing                   rc=0  Ran 2 tests in 0.042s  OK
scripts.foundations.test_measure_footprint_shape_correlation   rc=0  Ran 11 tests in 1.348s  OK
scripts.foundations.test_census_legacy_void_signal             rc=0  Ran 10 tests in 0.451s  OK
```

### m9-whole-volume-voxel

```
scripts.foundations.test_prototype_voxel_editor                rc=0  Ran 88 tests in 14.631s  OK
```

### m10-voxel-placement

```
scripts.voxel_placement.test_analyze_scale                     rc=0  Ran 3 tests in 0.000s  OK
scripts.voxel_placement.test_analyze_tournament_rl             rc=0  Ran 7 tests in 0.001s  OK
scripts.voxel_placement.test_closeness                         rc=0  Ran 15 tests in 0.893s  OK
scripts.voxel_placement.test_consensus                         rc=0  Ran 7 tests in 0.155s  OK
scripts.voxel_placement.test_generate                          rc=0  Ran 1 test in 0.000s  OK (skipped=1)
scripts.voxel_placement.test_geometry                          rc=0  Ran 6 tests in 0.029s  OK
scripts.voxel_placement.test_height_regressor                  rc=0  Ran 10 tests in 1.503s  OK
scripts.voxel_placement.test_legal_mask                        rc=0  Ran 8 tests in 2.156s  OK
scripts.voxel_placement.test_mask                              rc=0  Ran 6 tests in 0.001s  OK
scripts.voxel_placement.test_pair_audit                        rc=0  Ran 6 tests in 0.001s  OK
scripts.voxel_placement.test_policy                            rc=0  Ran 8 tests in 6.646s  OK
scripts.voxel_placement.test_preference                        rc=0  Ran 4 tests in 0.026s  OK
scripts.voxel_placement.test_tournament_rl                     rc=0  Ran 4 tests in 0.001s  OK
```

### m11-town-pipeline

```
scripts/server/test_footprint_extract.py                       rc=0  ALL CHECKS PASSED
scripts/server/test_town_generate.py --geometry-only           rc=0  [skip] model-backed checks (--geometry-only)
```
