#!/bin/bash
# one from-scratch seed: SEED=N THREADS=T STEPS=S bash run_r1.sh  -> logs/run_r1_sN.txt gets DONE/FAILED marker
set -u
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
SD=${SEED:?}; T=${THREADS:-6}; ST=${STEPS:-6000}
echo "[$(date +%T)] START r1_s$SD steps $ST threads $T" >> logs/run_r1_s$SD.txt
python train_r1.py --shares logs/shares_r1.json --out data/r1_s$SD.pt --seed $SD --steps $ST --threads $T --ref data/student_s12.pt > logs/r1_s${SD}_train.txt 2>&1
rc=$?
if [ $rc -ne 0 ] || ! grep -q "DONE TRAIN" logs/r1_s${SD}_train.txt; then echo "[$(date +%T)] FAILED r1_s$SD rc=$rc" >> logs/run_r1_s$SD.txt; exit 1; fi
echo "[$(date +%T)] DONE r1_s$SD" >> logs/run_r1_s$SD.txt
