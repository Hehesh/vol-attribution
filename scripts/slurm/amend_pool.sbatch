#!/bin/bash
# One multi-process step of the amended runs. Submit from the project directory:
#   sbatch --export=ALL,STEP=regimes|pool|blocks-analysis scripts/slurm/amend_pool.sbatch
#SBATCH --account=standard
#SBATCH --partition=main
#SBATCH --job-name=amend-pool
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
module load python/3.13.14
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -e
W=${SLURM_CPUS_PER_TASK:-8}
case "$STEP" in
  regimes)
    cat scripts/slurm/amend_regimes.txt > logs/amend_regime_games.txt
    .venv/bin/python scripts/run_weekly_regimes.py --manifest logs/amend_regime_games.txt --workers "$W" \
        --summary outputs/amend/weekly/regimes/summary.csv ;;
  pool)
    while read -r CMD; do echo "$CMD"; .venv/bin/python $CMD; done < scripts/slurm/amend_pool.txt ;;
  blocks-analysis)
    .venv/bin/python scripts/analyse_weekly_blocks.py --base outputs/amend/weekly \
        --manifest scripts/slurm/amend_blocks.txt --workers "$W"
    .venv/bin/python scripts/slim_blocks.py --blocks outputs/amend/weekly/blocks --out outputs/amend/weekly/blocks_slim
    .venv/bin/python scripts/analyse_exp.py --tag har --model HAR --dir outputs/amend/exp --out outputs/amend/exp_analysis
    .venv/bin/python scripts/analyse_exp.py --tag xgb --model XGBoost --dir outputs/amend/exp --out outputs/amend/exp_analysis
    for M in har:HAR xgb:XGBoost; do
      .venv/bin/python scripts/analyse_h4.py --tag ${M%:*} --model ${M#*:} --dir outputs/amend/exp --out outputs/amend/exp_analysis
      .venv/bin/python scripts/analyse_h5.py --tag ${M%:*} --model ${M#*:} --dir outputs/amend/exp --out outputs/amend/exp_analysis
    done
    .venv/bin/python scripts/analyse_curves.py --root outputs/amend/exp_analysis
    .venv/bin/python scripts/make_holm.py --root outputs/amend/exp_analysis
    for M in HAR XGBoost; do
      .venv/bin/python scripts/analyse_oracle.py --model $M --dir outputs/amend/oracle --out outputs/amend/oracle_analysis
    done
    for P in audit lengths vardecomp; do
      .venv/bin/python scripts/analyse_section11.py $P --root outputs/amend --out outputs/amend/section11_analysis
    done ;;
  *) echo "unknown STEP '$STEP'"; exit 1 ;;
esac
