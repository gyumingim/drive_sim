#!/bin/bash
# cyc11 finals queue: seed-0 checkpoints after the s9 final, then seed-1 checkpoints when trained; then 920000 continuity; PROCS=4
cd "$(dirname "$0")"
until grep -q "FINAL EVAL DONE" logs/pipe_final_b.txt; do sleep 20; done
MODELS="c11f_s0=data/c11f_s0.pt c11c_s0=data/c11c_s0.pt c11s_s0=data/c11s_s0.pt" SEED0=930000 TAG=final11 PROCS=${PROCS:-4} bash final_eval10.sh
for N in c11c_s1 c11f_s1 c11s_s1; do
  case $N in c11c_s*) A=ctl;; c11f_s*) A=fix;; c11s_s*) A=scale;; esac
  until grep -q "DONE\|FAILED" logs/run_${A}1.txt 2>/dev/null; do sleep 20; done
  MODELS="$N=data/$N.pt" SEED0=930000 TAG=final11 PROCS=${PROCS:-4} bash final_eval10.sh
done
echo "[$(date +%T)] ALL FINAL11 DONE"
