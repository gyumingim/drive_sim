#!/bin/bash
# cyc11 generalisation: night sets seen junction road types (tee skew double) + unseen (yjunc five), name NAME_gen11
# MODELS="name=ckpt ..." PROCS=8 bash gen_eval11.sh
cd "$(dirname "$0")"
P=${PROCS:-8}
for m in $MODELS; do
  n=${m%%=*}; f=${m#*=}
  echo "[$(date +%T)] gen11 $n ($f)"
  python scen_eval.py --student "$f" --name ${n}_gen11 --suite night --night_sets tee,skew,double,yjunc,five --procs $P > logs/gen11_${n}.txt 2>&1 || { echo "FAILED $n"; exit 1; }
  grep -o '"night done.*' logs/gen11_${n}.txt; tail -n 1 logs/gen11_${n}.txt | cut -c1-200
done
echo "[$(date +%T)] GEN EVAL DONE"
