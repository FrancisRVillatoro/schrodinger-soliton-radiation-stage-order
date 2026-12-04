#!/bin/sh
# Phase 3E: all computations.  Usage: NPROC=2 ./run_f3e.sh > calc_f3e.log 2>&1
# Each stage appends one JSON line per job to rows_f3e_<stage>.jsonl and skips the jobs already present.
set -e
cd "$(dirname "$0")"
for st in main checks; do
  python3 calc_f3e.py $st
done
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
