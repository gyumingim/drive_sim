#!/bin/bash
# cyc13 training: rounds of 2 (ctl + feat of one seed), 6 threads each, 45-min cap, 1000 steps; SRC_MULT/REC/EXTRA_FILES from env (set before training, see decisions.md)
cd "$(dirname "$0")"
for SD in 0 1 2; do
  ARM=ctl SEED=$SD THREADS=6 MIN=45 bash run_c13.sh > logs/run_ctl${SD}.txt 2>&1 & P1=$!
  sleep 60
  ARM=feat SEED=$SD THREADS=6 MIN=45 bash run_c13.sh > logs/run_feat${SD}.txt 2>&1 & P2=$!
  wait $P1; wait $P2
  echo "[$(date +%T)] round seed $SD done: $(tail -n1 logs/run_ctl${SD}.txt) | $(tail -n1 logs/run_feat${SD}.txt)"
done
echo "[$(date +%T)] TRAIN PIPE DONE"
