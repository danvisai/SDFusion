#!/bin/bash
# verify.sh - m9-whole-volume-voxel: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.foundations.test_prototype_voxel_editor
