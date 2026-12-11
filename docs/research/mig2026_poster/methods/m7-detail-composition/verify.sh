#!/bin/bash
# verify.sh - m7-detail-composition: unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.server.test_element_retrieval_baseline \
  scripts.foundations.test_build_element_library \
  scripts.foundations.test_decide_c2_kill_gate \
  scripts.appearance.test_relief_displace \
  scene.test_surface_sampling
rc=$?
run_script scripts/server/test_facade_detail.py scripts/server/test_landmarks.py scripts/test_composer_detail.py scripts/test_diff_recipe.py scripts/server/test_coherent_add_bake.py
src=$?
echo "MISSING-ARTIFACT scripts/server/test_detail_generator.py (needs outputs/detail_generator/detail_gen.pth; retrain with scripts/train_detail_generator.py)"
[ $rc -ne 0 ] || [ $src -ne 0 ] && exit 1
exit 0
