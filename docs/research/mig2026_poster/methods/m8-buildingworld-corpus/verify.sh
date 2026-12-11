#!/bin/bash
# verify.sh - m8-buildingworld-corpus: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  scripts.foundations.test_ingest_buildingworld \
  scripts.foundations.test_ingest_surfaces_buildingworld \
  scripts.foundations.test_buildingworld_spatial_keys \
  scripts.foundations.test_buildingworld_stratified_split \
  scripts.foundations.test_assign_buildingworld_region_buckets \
  scripts.foundations.test_dedup_buildingworld_geometric \
  scripts.foundations.test_a2_buildingworld_bar \
  scripts.foundations.test_score_buildingworld_checkpoint \
  scripts.foundations.test_pilot_buildingworld_roof_families \
  scripts.foundations.test_recover_program_labels_buildingworld \
  scripts.foundations.test_stratified_split \
  scripts.foundations.test_frozen_corpus \
  scripts.foundations.test_corpus_ledger \
  scripts.foundations.test_source_provenance \
  scripts.foundations.test_data_sources \
  scripts.foundations.test_make_splits \
  scripts.foundations.test_concat_real_massing \
  scripts.foundations.test_measure_footprint_shape_correlation \
  scripts.foundations.test_census_legacy_void_signal
