#!/bin/bash
# cyc14 finals (report only): starts in the last training round (F2 alone); refs first, then all checkpoints; gen11 for R/B at the end
cd "$(dirname "$0")"; source procs14.sh
echo 0 > logs/procs_final.txt
until grep -q "REF PIPE DONE" logs/pipe14_ref.txt 2>/dev/null && { grep -q "^train F2" logs/phase.txt || grep -q "TRAIN PIPE DONE" logs/pipe14_train.txt; }; do sleep 30; done
for m in s10=data/student_s10.pt expert= s9=data/student_s9.pt R0 B0 B1 F0 G0 F1 G1 B2 F2; do
  case $m in *=*) n=${m%%=*}; f=${m#*=};; *) n=c14${m:0:1}; n=${n,,}_s${m:1:1}; f=data/$n.pt
     until grep -q "DONE\|FAILED" logs/run_$m.txt 2>/dev/null; do sleep 20; done; grep -q "DONE c14" logs/run_$m.txt || continue;; esac
  P=$(nfree final); echo "[$(date +%T)] final $n (procs $P)"
  python eval14.py --student "$f" --name $n --set final --procs $P > logs/eval_${n}_final.txt 2>&1 || echo "final failed $n"
  echo "[$(date +%T)] final $n done"
done
for n in c14r_s0 c14b_s0 c14b_s1 c14b_s2; do
  [ -f data/$n.pt ] || continue; P=$(nfree final); MODELS="$n=data/$n.pt" PROCS=$P bash gen_eval11.sh > /dev/null; echo "[$(date +%T)] gen $n done"
done
echo 0 > logs/procs_final.txt
echo "[$(date +%T)] FINAL PIPE DONE"
