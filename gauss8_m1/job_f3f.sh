#!/usr/bin/env bash
# Phase 3F on Picasso: runs the frozen run_f3f.sh unchanged (stage main, 28 relaxations; then stage checks, 40 jobs)
# with 40 worker processes, and packs the result rows and the log for download.
# Submitted with --output on the sbatch line; every path starts from $FSCRATCH.
#SBATCH --job-name=f3f_gauss8
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=24G
#SBATCH --time=01:30:00
P=$FSCRATCH/radiacion_temporal/fase3f
module purge
module load python/3.11.4
export PYTHONPATH=$P/pylib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $P/code
NPROC=40 ./run_f3f.sh > calc_f3f.log 2>&1
tar -czf $P/out/fase3f_resultados.tar.gz $(ls rows_f3f_main.jsonl rows_f3f_checks.jsonl 2>/dev/null) calc_f3f.log
