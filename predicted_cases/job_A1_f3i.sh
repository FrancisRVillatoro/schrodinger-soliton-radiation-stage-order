#!/usr/bin/env bash
# Phase 3I on Picasso, repair of check A1 (reparacion_A1_f3i.txt): the reference one-step defect of the 28 runs, with the
# stage iteration on midpoints, in 8 worker processes (longest first), and the rows and the log packed for download.
# Submitted with --output on the sbatch line; every path starts from $FSCRATCH.
#SBATCH --job-name=f3i_A1
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:45:00
P=$FSCRATCH/radiacion_temporal/fase3i
module purge
module load python/3.11.4
export PYTHONPATH=$P/pylib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $P/code
NPROC=8 python3 calc_A1_f3i.py > calc_A1_f3i_$SLURM_JOB_ID.log 2>&1
tar -czf $P/out/fase3i_A1_resultados.tar.gz $(ls rows_A1_f3i.jsonl rows_A1_f3i_errors.jsonl calc_A1_f3i_*.log 2>/dev/null)
