#!/bin/bash
# verify.sh - m5-height-map-program: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scene.test_sdf_edit \
  scripts.foundations.test_recover_massing_programs \
  scripts.foundations.test_train_height_map_generator \
  scripts.foundations.test_carving_trace \
  scripts.foundations.test_block_coordination_real_footprints \
  scripts.foundations.test_guided_edit_completion_proxy \
  scripts.foundations.test_eval_massing_arms \
  scripts.foundations.test_five_arm_scorecard \
  scripts.foundations.test_measure_scoring_optimum \
  scripts.foundations.test_void_semantic_sample \
  scripts.foundations.test_human_eval_rubric
