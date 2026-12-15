#!/bin/bash
# cyc13: per checkpoint (as soon as trained): gate set + generalisation, gate13 judgement; then finals for all 6 (14 procs after training + refs)
cd "$(dirname "$0")"
procs() { grep -q "TRAIN PIPE DONE" logs/pipe13_train.txt 2>/dev/null && echo 12 || echo 4; }
until grep -q "gen s10 done" logs/pipe13_ref.txt 2>/dev/null; do sleep 20; done
CK=""
for SD in 0 1 2; do for A in ctl feat; do
  N=c13${A:0:1}_s$SD
  until grep -q "DONE\|FAILED" logs/run_${A}${SD}.txt 2>/dev/null; do sleep 20; done
  grep -q "DONE c13" logs/run_${A}${SD}.txt || { echo "[$(date +%T)] $N training failed, skip"; continue; }
  CK="$CK $N=data/$N.pt"; P=$(procs)
  echo "[$(date +%T)] gate eval $N (procs $P)"
  python eval13.py --student data/$N.pt --name $N --set gate --procs $P > logs/eval_${N}_gate.txt 2>&1 || { echo "gate eval failed $N"; continue; }
  MODELS="$N=data/$N.pt" PROCS=$P bash gen_eval11.sh > /dev/null
  python gate13.py $N > logs/gate13_$N.txt 2>&1; echo "[$(date +%T)] $N: $(tail -n 1 logs/gate13_$N.txt)"
done; done
echo "[$(date +%T)] GATE DONE"
until grep -q "TRAIN PIPE DONE" logs/pipe13_train.txt 2>/dev/null; do sleep 20; done
for m in $CK; do
  n=${m%%=*}; f=${m#*=}; P=12; grep -q "REF PIPE DONE" logs/pipe13_ref.txt || P=9
  python eval13.py --student "$f" --name $n --set final --procs $P > logs/eval_${n}_final.txt 2>&1 || echo "final failed $n"
  echo "[$(date +%T)] final $n done"
done
echo "[$(date +%T)] GATE PIPE DONE"
