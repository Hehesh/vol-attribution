#!/bin/bash
# Block-attribution analyses on the cluster (the raw files stay there). Submit from the project directory:
#   sbatch scripts/slurm/weekly_analysis.sbatch
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --job-name=wk-analyse
#SBATCH --cpus-per-task=24
#SBATCH --mem=72G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
VENV=${VENV:-$HOME/thesis/.venv}
"$VENV/bin/python" scripts/analyse_weekly_blocks.py --workers 24 && "$VENV/bin/python" scripts/slim_blocks.py
