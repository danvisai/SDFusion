#!/bin/bash
# Shared helper for every method's verify.sh. Source it, then call: run_unittests <module>...
# Runs from the repo root with the project env; LD_* are unset as the README requires.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
PY="${SDF_PY:-$REPO/sdfusion/bin/python}"
cd "$REPO" || exit 2
run_unittests() {
  local fail=0 mod
  for mod in "$@"; do
    out=$(timeout "${SDF_TEST_TIMEOUT:-900}" env -u LD_PRELOAD -u LD_LIBRARY_PATH "$PY" -m unittest "$mod" 2>&1); rc=$?
    summary=$(echo "$out" | grep -E '^(OK|FAILED)' | tail -1)
    ran=$(echo "$out" | grep -E '^Ran ' | tail -1)
    if echo "$ran" | grep -q '^Ran 0 tests'; then summary="NO-TESTS (module is a script or needs a live service; not counted as a pass)"; fi
    printf '%-62s rc=%s  %s  %s\n' "$mod" "$rc" "$ran" "$summary"
    [ $rc -ne 0 ] && fail=1
  done
  return $fail
}

# run_script "<path> [args]"...: for tests that are plain scripts (not unittest-collectable).
# A script passes when it exits 0. Scripts that need artifacts that are absent on disk are reported
# as MISSING-ARTIFACT by the caller, not run.
run_script() {
  local fail=0 spec
  for spec in "$@"; do
    out=$(timeout "${SDF_TEST_TIMEOUT:-900}" env -u LD_PRELOAD -u LD_LIBRARY_PATH "$PY" $spec 2>&1); rc=$?
    printf '%-62s rc=%s  %s\n' "$spec" "$rc" "$(echo "$out" | tail -1 | cut -c1-80)"
    [ $rc -ne 0 ] && fail=1
  done
  return $fail
}
