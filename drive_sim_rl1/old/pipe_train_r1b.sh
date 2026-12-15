#!/bin/bash
# RESUMABLE GPU training pipeline: seeds 0,1,2 ONE AT A TIME. Finished seeds (DONE marker) are skipped; a partial seed resumes from data/r1_sN.pt.ckpt.
# Re-run after a crash/reboot:  cd <S>/drive_sim_r1 && bash pipe_train_gpu.sh   (also restart the eval queue: bash pipe_post.sh)
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=/c/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe   # CUDA torch 2.11 (cu128)
STEPS=32000
for SD in 0 1 2; do
  R=logs/run_r1b_s$SD.txt
  if [ -f $R ] && grep -q "DONE r1b_s$SD" $R; then echo "[$(date +%T)] skip r1b_s$SD (done)" >> logs/pipe_train_r1b.txt; continue; fi
  echo "[$(date +%T)] START r1b_s$SD steps $STEPS gpu $( [ -f data/r1b_s$SD.pt.ckpt ] && echo resume )" >> $R
  $PY train_r1_gpu.py --shares logs/shares_r1.json --out data/r1b_s$SD.pt --seed $SD --steps $STEPS --resume 1 --val_every 2000 --ckpt_every 1000 --snap_every 0 --sleep_ms 9 >> logs/r1b_s${SD}_train.txt 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "DONE TRAIN data/r1b_s$SD.pt" logs/r1b_s${SD}_train.txt; then echo "[$(date +%T)] FAILED r1b_s$SD rc=$rc" >> $R; exit 1; fi
  echo "[$(date +%T)] DONE r1b_s$SD" >> $R
  sleep 20   # GPU cool-down between runs
done
echo "[$(date +%T)] PIPE TRAIN GPU END" >> logs/pipe_train_r1b.txt
