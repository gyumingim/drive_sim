#!/bin/bash
# cyc14 gate pipe: F/G checkpoints as soon as trained -> gate set + generalisation (procs adaptive)
cd "$(dirname "$0")"; source procs14.sh
until grep -q "gen s10 done" logs/pipe14_ref.txt 2>/dev/null; do sleep 20; done
for N in F0 G0 F1 G1 F2; do
  T=c14${N:0:1}; T=${T,,}_s${N:1:1}
  until grep -q "DONE\|FAILED" logs/run_$N.txt 2>/dev/null; do echo 0 > logs/procs_gate.txt; sleep 20; done
  grep -q "DONE c14" logs/run_$N.txt || { echo "[$(date +%T)] $T training failed, skip"; continue; }
  P=$(nfree gate); echo "[$(date +%T)] gate eval $T (procs $P)"
  python eval14.py --student data/$T.pt --name $T --set gate --procs $P > logs/eval_${T}_gate.txt 2>&1 || echo "gate eval failed $T"
  P=$(nfree gate); MODELS="$T=data/$T.pt" PROCS=$P bash gen_eval11.sh > /dev/null
  echo "[$(date +%T)] $T gate+gen done: $(tail -n 1 logs/eval_${T}_gate.txt | cut -c1-120)"
done
echo 0 > logs/procs_gate.txt
echo "[$(date +%T)] GATE PIPE DONE"
