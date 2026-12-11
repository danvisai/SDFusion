#!/bin/bash
# verify.sh - m2-sdedit-transform: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.eval.test_transform_vs_noise \
  scripts.eval.test_sculpt_strength_sweep \
  scripts.eval.test_two_afc_study \
  scripts.eval.test_analyze_two_afc \
  scripts.foundations.test_latent_corrector
rc=$?
run_script scripts/server/test_sdedit_refine.py scripts/server/test_endpoint_sdedit.py
src=$?
[ $rc -ne 0 ] || [ $src -ne 0 ] && exit 1
exit 0
