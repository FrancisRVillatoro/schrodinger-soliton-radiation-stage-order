#!/usr/bin/env bash
# Phase 3G on Picasso: runs the frozen run_f3g.sh unchanged (stage main, 14 relaxations; then stage checks, 24 jobs)
# with 24 worker processes, and packs the result rows and the log for download.  The log name carries the job number,
# so that a later submission (which skips the jobs already done) does not overwrite it.
# Submitted with --output on the sbatch line; every path starts from $FSCRATCH.
#SBATCH --job-name=f3g_gauss10
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=01:30:00
P=$FSCRATCH/radiacion_temporal/fase3g
module purge
module load python/3.11.4
export PYTHONPATH=$P/pylib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $P/code
NPROC=24 ./run_f3g.sh > calc_f3g_$SLURM_JOB_ID.log 2>&1
tar -czf $P/out/fase3g_resultados.tar.gz $(ls rows_f3g_main.jsonl rows_f3g_checks.jsonl calc_f3g_*.log 2>/dev/null)
