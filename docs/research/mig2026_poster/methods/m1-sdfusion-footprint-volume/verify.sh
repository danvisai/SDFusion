#!/bin/bash
# verify.sh - m1-sdfusion-footprint-volume: runs the unit/contract tests that cover this method (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_unittests \
  models.test_shape_codec
