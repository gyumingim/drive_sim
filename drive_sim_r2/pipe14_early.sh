#!/bin/bash
# cyc14: use idle cores during training for finals of refs/R0/B0 (4 procs; eval14 skips existing finals so pipe14_final will skip these)
cd "$(dirname "$0")"
for m in s10=data/student_s10.pt expert= s9=data/student_s9.pt c14r_s0=data/c14r_s0.pt c14b_s0=data/c14b_s0.pt; do
  n=${m%%=*}; f=${m#*=}
  [ -f data/eval_s/${n}_final.json ] && continue
  grep -q "^train F2" logs/phase.txt && break
  echo 4 > logs/procs_early.txt
  python eval14.py --student "$f" --name $n --set final --procs 4 > logs/eval_${n}_final.txt 2>&1 || echo "final failed $n"
  echo "[$(date +%T)] early final $n done"
done
echo 0 > logs/procs_early.txt; echo "[$(date +%T)] EARLY PIPE DONE"
