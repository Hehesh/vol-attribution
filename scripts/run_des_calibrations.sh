#!/bin/bash
# Runs the remaining null-calibration variants sequentially (local, 6 workers). Waits for the first HAR job.
cd "$(dirname "$0")/.." || exit 1
while kill -0 1459 2>/dev/null; do sleep 10; done
for spec in "XGBoost" "HAR --in-range" "XGBoost --in-range" "HAR --exclude-years 2020" "XGBoost --exclude-years 2020"; do
  tag=$(echo "$spec" | tr ' ' '_' | tr -d '-')
  python scripts/run_null_calibration.py --model $spec --reps 1000 --power-reps 200 --workers 6 > outputs/des/null_calibration_$tag.log 2>&1
done
echo ALLDONE > outputs/des/calibrations_done.flag
