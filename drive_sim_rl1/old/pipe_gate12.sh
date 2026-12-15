#!/bin/bash
# cyc12 gate -> night (scen passers) per checkpoint as soon as its round is trained (4 procs while training runs, 14 after);
# then finals 940000 + generalisation for all 6.
cd "$(dirname "$0")"
procs() { grep -q "TRAIN PIPE DONE" logs/pipe_train12.txt 2>/dev/null && echo 14 || echo 4; }
until grep -q "gate eval s10_ref12 done" logs/pipe_ref12.txt 2>/dev/null; do sleep 15; done
CK=""
for SD in 0 1 2; do for A in ctl data; do
  N=c12${A:0:1}_s$SD
  until grep -q "DONE\|FAILED" logs/run_${A}${SD}.txt 2>/dev/null; do sleep 15; done
  grep -q DONE logs/run_${A}${SD}.txt || { echo "[$(date +%T)] $N training failed, skip"; continue; }
  CK="$CK $N=data/$N.pt"; P=$(procs)
  echo "[$(date +%T)] gate eval $N (procs $P)"
  bash gate_eval10.sh $N data/$N.pt $P || { echo "[$(date +%T)] gate eval failed $N"; continue; }
  python gate_c12.py $N > logs/gate_c12_$N.txt 2>&1; cat logs/gate_c12_$N.txt
  if grep -q "SCEN_PART PASS" logs/gate_c12_$N.txt; then
    P=$(procs); echo "[$(date +%T)] night suites $N (procs $P)"
    python scen_eval.py --student data/$N.pt --name $N --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P > logs/gate_${N}_c.txt 2>&1 || echo "night failed $N"
    python gate_c12.py $N > logs/gate_c12_${N}_full.txt 2>&1; cat logs/gate_c12_${N}_full.txt
  fi
done; done
echo "[$(date +%T)] GATE DONE"
until grep -q "REF PIPE DONE" logs/pipe_ref12.txt 2>/dev/null; do sleep 15; done
until grep -q "TRAIN PIPE DONE" logs/pipe_train12.txt 2>/dev/null; do sleep 15; done
MODELS="$CK" SEED0=940000 TAG=final12 PROCS=14 bash final_eval10.sh
echo "[$(date +%T)] FINAL DONE"
MODELS="s10=data/student_s10.pt $CK" PROCS=14 bash gen_eval11.sh
echo "[$(date +%T)] GATE PIPE DONE"
