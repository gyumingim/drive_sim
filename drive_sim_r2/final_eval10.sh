#!/bin/bash
# FINAL eval (cyc10, x10 code): MODELS="name=ckpt ..." (ckpt '' -> expert) SEED0=920000 TAG=final10 PROCS=8 [FAMS=..] bash final_eval10.sh
cd "$(dirname "$0")"
P=${PROCS:-8}; S0=${SEED0:-920000}; TG=${TAG:-final10}; FM=${FAMS:-rot,uns,obs,clo,aly,sch}
for m in $MODELS; do
  n=${m%%=*}; f=${m#*=}
  echo "[$(date +%T)] $n ($f) seeds $S0.. x200 fams $FM"
  python scen_eval.py --student "$f" --name ${n}_${TG} --suite scen --scen_seed0 $S0 --n_scen 200 --fams $FM --procs $P > logs/${TG}_${n}.txt 2>&1 || { echo "FAILED $n"; exit 1; }
  grep EVAL logs/${TG}_${n}.txt | cut -c1-300
done
echo "[$(date +%T)] FINAL EVAL DONE $TG"
