#!/bin/sh
# Phase 3G: all computations.  Usage: NPROC=24 ./run_f3g.sh > calc_f3g.log 2>&1
# Each stage appends one JSON line per job to rows_f3g_<stage>.jsonl and skips the jobs already present.
set -e
cd "$(dirname "$0")"
for st in main checks; do
  python3 calc_f3g.py $st
done
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
