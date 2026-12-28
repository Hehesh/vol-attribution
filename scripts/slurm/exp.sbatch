#!/bin/bash
# Usage: sbatch --array=0-112%40 --job-name=har --export=ALL,MODEL=HAR,TAG=har,EXTRA="--perms 200" scripts/slurm/exp.sbatch
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "$HOME/thesis" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/run_exp.py --model "$MODEL" --tag "$TAG" $EXTRA
