#!/bin/bash
# One array for all weekly-extension tasks, so the concurrency cap (%N) bounds total use. One core per task.
#   sbatch --array=0-<last>%48 --export=ALL,MANIFEST=scripts/slurm/manifest.txt scripts/slurm/weekly_array.sbatch
# Submit from the project directory. VENV defaults to the existing environment in ~/thesis.
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --job-name=weekly
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "$SLURM_SUBMIT_DIR" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
VENV=${VENV:-$HOME/thesis/.venv}
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[ -n "$CMD" ] || { echo "no task at index $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "$CMD"
"$VENV/bin/python" $CMD
