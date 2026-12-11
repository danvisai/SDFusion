#!/bin/bash
# verify.sh - m4-vecset-a2-latent-set: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  models.test_shape_codec \
  models.test_token_alignment \
  models.test_monolith_diffusion \
  scripts.test_train_vecset_solidity \
  scripts.foundations.test_precompute_vecset_latents \
  scripts.foundations.test_vecset_cohort \
  scripts.foundations.test_probe_surface_gradient_conflict \
  scripts.foundations.test_probe_surface_loss_order \
  scripts.foundations.test_run_aligned_retrain \
  scripts.foundations.test_summarize_issue92 \
  scripts.foundations.test_analyze_issue93_strength_band \
  scripts.foundations.test_dora_frozen_gate \
  scripts.foundations.test_seal_a2_source \
  scripts.foundations.test_train_monolith \
  scripts.foundations.test_generate_monolith_arm \
  scripts.foundations.test_diagnose_monolith_collapse \
  scripts.foundations.test_build_monolith_pairs
