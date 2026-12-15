#!/bin/bash
# cyc11 round B (restarted 18:11 with a 50-min cap so seed-1 runs are not starved under eval contention)
cd "$(dirname "$0")"
MIN=50 ARM=ctl SEED=1 bash run_c11.sh > logs/run_ctl1.txt 2>&1 & P4=$!
MIN=50 ARM=fix SEED=1 bash run_c11.sh > logs/run_fix1.txt 2>&1 & P5=$!
until grep -q "DONE\|FAILED" logs/run_scale0.txt; do sleep 15; done
echo "[$(date +%T)] scale0 done"
MIN=50 ARM=scale SEED=1 bash run_c11.sh > logs/run_scale1.txt 2>&1 & P6=$!
wait $P4; E4=$?; wait $P5; E5=$?; wait $P6; E6=$?
echo "[$(date +%T)] seed1 exits ctl=$E4 fix=$E5 scale=$E6"
echo "[$(date +%T)] TRAIN PIPE DONE"
