#!/bin/bash
# cyc12 (restarted 21:31 after RAM exhaustion with 6 concurrent runs, ~20 GB each): rounds of 2 = paired ctl+data of one seed,
# 6 threads each, 40-min cap, max 1000 steps. Same cap/threads for every run.
cd "$(dirname "$0")"
for SD in 0 1 2; do
  ARM=ctl SEED=$SD THREADS=6 MIN=40 bash run_c12.sh > logs/run_ctl${SD}.txt 2>&1 & P1=$!
  sleep 45
  ARM=data SEED=$SD THREADS=6 MIN=40 bash run_c12.sh > logs/run_data${SD}.txt 2>&1 & P2=$!
  wait $P1; wait $P2
  echo "[$(date +%T)] round seed $SD done: $(tail -n1 logs/run_ctl${SD}.txt) | $(tail -n1 logs/run_data${SD}.txt)"
done
echo "[$(date +%T)] TRAIN PIPE DONE"
