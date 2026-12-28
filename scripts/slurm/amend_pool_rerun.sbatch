#!/bin/bash
# Rerun of the two unfinished lines of amend_pool.txt (job 462861 failed at xgboost_rich).
# Compute nodes ship an older OpenSSL than the python module needs, so parquet reading failed
# there. The two libraries are taken from the cluster's miniconda install; no code changes.
# Submit from the project directory: sbatch scripts/slurm/amend_pool_rerun.sbatch
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --job-name=amend-pool2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p .ssl-shim
ln -sf /hopper/software/miniconda3/lib/libcrypto.so.3 /hopper/software/miniconda3/lib/libssl.so.3 .ssl-shim/
export LD_LIBRARY_PATH="$PWD/.ssl-shim:$LD_LIBRARY_PATH"
set -e
grep -E 'tag xgboost_rich|run_hssr_sim' scripts/slurm/amend_pool.txt |
    while read -r CMD; do echo "$CMD"; .venv/bin/python $CMD; done
