#!/bin/bash
# seeds 0,1 in parallel; seed 2 starts when the first of them ends (max 2 training processes at once)
cd "$(dirname "$0")"
STEPS=${STEPS:-6000}
SEED=0 THREADS=6 STEPS=$STEPS bash run_r1.sh & P0=$!
sleep 60
SEED=1 THREADS=6 STEPS=$STEPS bash run_r1.sh & P1=$!
wait -n $P0 $P1
echo "[$(date +%T)] first seed ended, start seed 2" >> logs/pipe_train.txt
SEED=2 THREADS=6 STEPS=$STEPS bash run_r1.sh & P2=$!
wait
echo "[$(date +%T)] PIPE TRAIN END" >> logs/pipe_train.txt
