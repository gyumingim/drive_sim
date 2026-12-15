#!/bin/bash
# cyc10: train seed pairs (fix+ctl in parallel, 8 threads each), seed 0 then seed 1. Logs logs/pipe_train.txt
cd "$(dirname "$0")"
for SD in 0 1; do
  python st.py train "seed$SD" "training c10f_s$SD + c10c_s$SD in parallel (8 threads each, 1200 steps max, 45 min cap)" "~18:00"
  ARM=fix SEED=$SD bash run_c10.sh > logs/run_fix$SD.txt 2>&1 & P1=$!
  ARM=ctl SEED=$SD bash run_c10.sh > logs/run_ctl$SD.txt 2>&1 & P2=$!
  wait $P1; E1=$?; wait $P2; E2=$?
  echo "[$(date +%T)] seed $SD exits fix=$E1 ctl=$E2"; cat logs/run_fix$SD.txt logs/run_ctl$SD.txt | cut -c1-300
done
echo "[$(date +%T)] TRAIN PIPE DONE"
