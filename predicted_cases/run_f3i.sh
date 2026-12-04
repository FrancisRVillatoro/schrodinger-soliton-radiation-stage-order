#!/bin/sh
# Phase 3I: all computations in one pool (relaxations and checks, longest first).  Usage: NPROC=16 ./run_f3i.sh > calc_f3i.log 2>&1
# Relaxations go to rows_f3i_main.jsonl and checks to rows_f3i_checks.jsonl, one JSON line per job; the jobs already
# present in either file are skipped, so a later submission resumes an interrupted one.
set -e
cd "$(dirname "$0")"
python3 calc_f3i.py all
echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
