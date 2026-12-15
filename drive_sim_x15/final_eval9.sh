#!/bin/bash
# FINAL eval (cyc9, x9 code): MODELS="name=ckpt ..." (ckpt '' -> expert) SEED0=910000 TAG=final9 PROCS=15 bash final_eval9.sh
cd "$(dirname "$0")"
P=${PROCS:-15}; S0=${SEED0:-910000}; TG=${TAG:-final9}
for m in $MODELS; do
  n=${m%%=*}; f=${m#*=}
  echo "[$(date +%T)] $n ($f) seeds $S0.. x200"
  python scen_eval.py --student "$f" --name ${n}_${TG} --suite scen --scen_seed0 $S0 --n_scen 200 --procs $P > logs/${TG}_${n}.txt 2>&1 || { echo "FAILED $n"; exit 1; }
  grep EVAL logs/${TG}_${n}.txt | cut -c1-600
done
echo "[$(date +%T)] FINAL EVAL DONE $TG"
