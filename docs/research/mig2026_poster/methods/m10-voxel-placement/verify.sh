#!/bin/bash
# verify.sh - m10-voxel-placement: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.voxel_placement.test_analyze_scale \
  scripts.voxel_placement.test_analyze_tournament_rl \
  scripts.voxel_placement.test_closeness \
  scripts.voxel_placement.test_consensus \
  scripts.voxel_placement.test_generate \
  scripts.voxel_placement.test_geometry \
  scripts.voxel_placement.test_height_regressor \
  scripts.voxel_placement.test_legal_mask \
  scripts.voxel_placement.test_mask \
  scripts.voxel_placement.test_pair_audit \
  scripts.voxel_placement.test_policy \
  scripts.voxel_placement.test_preference \
  scripts.voxel_placement.test_tournament_rl
