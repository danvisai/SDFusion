#!/bin/bash
# verify.sh - m11-town-pipeline: footprint extraction and the town service geometry checks (CPU/headless).
source "$(dirname "$0")/../_lib.sh"
run_script scripts/server/test_footprint_extract.py "scripts/server/test_town_generate.py --geometry-only"
