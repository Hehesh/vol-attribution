#!/bin/bash
# Second batch (after the first queue finishes): re-run variants that failed or lacked interaction quantiles, plus D8 cutpoint specs.
cd "$(dirname "$0")/.." || exit 1
while [ ! -f outputs/des/calibrations_done.flag ]; do sleep 10; done
run() { tag=$(echo "$*" | tr ' ' '_' | tr -d '-'); python scripts/run_null_calibration.py "$@" --reps 1000 --power-reps 100 --workers 6 > outputs/des/null_calibration_$tag.log 2>&1; }
run --model HAR --power-reps 200
run --model XGBoost --in-range
for cuts in "5 50 95" "33 67" "10 30 70 90"; do
  run --model HAR --cuts $cuts
  run --model XGBoost --cuts $cuts
done
echo ALLDONE > outputs/des/calibrations2_done.flag
