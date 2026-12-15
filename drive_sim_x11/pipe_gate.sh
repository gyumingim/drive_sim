#!/bin/bash
# cyc11 gate pipeline: for each checkpoint (when trained): scen gate eval -> gate_c11.py; scen-part passers also get the night suites.
cd "$(dirname "$0")"
P=${PROCS:-6}
until grep -q "gate eval s9_ref11 done" logs/pipe_ref.txt 2>/dev/null; do sleep 15; done
for N in c11c_s0 c11f_s0 c11s_s0 c11c_s1 c11f_s1 c11s_s1; do
  case $N in c11c_s*) A=ctl;; c11f_s*) A=fix;; c11s_s*) A=scale;; esac; SD=${N: -1}
  until grep -q "DONE\|FAILED" logs/run_${A}${SD}.txt 2>/dev/null; do sleep 15; done
  grep -q DONE logs/run_${A}${SD}.txt || { echo "[$(date +%T)] $N training failed, skip"; continue; }
  echo "[$(date +%T)] gate eval $N"
  bash gate_eval10.sh $N data/$N.pt $P || { echo "[$(date +%T)] gate eval failed $N"; continue; }
  python gate_c11.py $N > logs/gate_c11_$N.txt 2>&1; cat logs/gate_c11_$N.txt
  if grep -q "SCEN_PART PASS" logs/gate_c11_$N.txt; then
    echo "[$(date +%T)] night suites $N"
    python scen_eval.py --student data/$N.pt --name $N --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P > logs/gate_${N}_c.txt 2>&1 || echo "night failed $N"
    python gate_c11.py $N > logs/gate_c11_${N}_full.txt 2>&1; cat logs/gate_c11_${N}_full.txt
  fi
done
echo "[$(date +%T)] GATE PIPE DONE"
