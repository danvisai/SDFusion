#!/bin/bash
# verify.sh - m6-retrieval-baselines: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.foundations.test_eval_massing_arms \
  scripts.foundations.test_buildingworld_baseline \
  scripts.foundations.test_baseline_gate_eval
