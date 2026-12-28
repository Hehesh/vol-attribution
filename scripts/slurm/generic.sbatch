#!/bin/bash
# sbatch --array=0-99%40 --job-name=audit --export=ALL,CMD="scripts/run_audit.py" scripts/slurm/generic.sbatch
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "$HOME/thesis" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python $CMD $EXTRA
