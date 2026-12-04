#!/bin/sh
# Phase 3D: all computations.  Usage: NPROC=2 ./run_f3d.sh > calc_f3d.log 2>&1
# Each stage appends one JSON line per job to rows_f3d_<stage>.jsonl and skips the jobs already present.
set -e
cd "$(dirname "$0")"
for st in main checks; do
  python3 calc_f3d.py $st
done
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
