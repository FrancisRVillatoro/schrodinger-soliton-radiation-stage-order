#!/usr/bin/env bash
# Phase 3I on Picasso: runs the frozen run_f3i.sh unchanged (81 jobs: 28 relaxations, 25 checks A4-A6 and 28 one-step
# defects, longest first) with 16 worker processes, and packs the result rows and the log for download.  The log name
# carries the job number, so that a later submission (which skips the jobs already done) does not overwrite it.
# Submitted with --output on the sbatch line; every path starts from $FSCRATCH.
#SBATCH --job-name=f3i_contraste
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=06:00:00
P=$FSCRATCH/radiacion_temporal/fase3i
module purge
module load python/3.11.4
export PYTHONPATH=$P/pylib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $P/code
NPROC=16 ./run_f3i.sh > calc_f3i_$SLURM_JOB_ID.log 2>&1
tar -czf $P/out/fase3i_resultados.tar.gz $(ls rows_f3i_main.jsonl rows_f3i_checks.jsonl rows_f3i_errors.jsonl calc_f3i_*.log 2>/dev/null)
