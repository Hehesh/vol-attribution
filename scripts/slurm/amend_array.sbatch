#!/bin/bash
# Single-core amended tasks; the array's %N cap bounds total use. Submit from the project directory:
#   sbatch --array=0-<last>%40 --export=ALL,MANIFEST=<file>[,OFFSET=<n>] scripts/slurm/amend_array.sbatch
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --job-name=amend
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
cd "$SLURM_SUBMIT_DIR" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LINE=$((SLURM_ARRAY_TASK_ID + ${OFFSET:-0} + 1))
CMD=$(sed -n "${LINE}p" "$MANIFEST")
[ -n "$CMD" ] || { echo "no task at line $LINE of $MANIFEST"; exit 1; }
echo "$CMD"
.venv/bin/python $CMD
