#!/bin/bash
# FINAL frozen eval (cyc8): seeds 900100..299, 200 / family, x8 code. Usage: MODELS="name=ckpt ..." PROCS=15 bash final_eval8.sh
cd "$(dirname "$0")"
P=${PROCS:-15}
for m in $MODELS; do
  n=${m%%=*}; f=${m#*=}
  echo "[$(date +%T)] $n ($f)"
  python scen_eval.py --student "$f" --name ${n}_final --suite scen --scen_seed0 900100 --n_scen 200 --procs $P > logs/final_${n}.txt 2>&1 || { echo "FAILED $n"; exit 1; }
  grep EVAL logs/final_${n}.txt | cut -c1-1500
done
echo "[$(date +%T)] FINAL EVAL DONE"
