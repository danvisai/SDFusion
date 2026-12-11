#!/bin/bash
# verify.sh - m3-dense-grid-massing: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.foundations.test_baseline_gate_eval \
  scripts.foundations.test_sdf_smoothness \
  scripts.eval.test_fid \
  scripts.eval.test_measure_scale_spectrum
rc=$?
run_script scripts/server/test_refine.py scripts/server/test_refine_displacement.py
src=$?
# These need trained artifacts that are absent on disk (purged from /scratch). They are reported, not run:
echo "MISSING-ARTIFACT scripts/foundations/test_interior_pull.py   (needs outputs/part_set_refiner/coherent_refiner.pth)"
echo "MISSING-ARTIFACT scripts/test_displacement_representation.py (needs outputs/fit_recipes_buildingnet/best_params.npz)"
[ $rc -ne 0 ] || [ $src -ne 0 ] && exit 1
exit 0
