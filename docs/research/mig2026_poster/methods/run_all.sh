#!/bin/bash
# Runs every method's verify.sh and prints one summary table. Exit code is non-zero if any method fails.
cd "$(dirname "$0")" || exit 2
overall=0
for d in m*/; do
  d=${d%/}
  echo "=== $d"; bash "$d/verify.sh"; rc=$?
  [ $rc -ne 0 ] && overall=1
  echo "--- $d exit=$rc"
done
exit $overall
