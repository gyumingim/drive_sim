#!/bin/bash
# cyc14 finals, 2 workers (replaces pipe14_final.sh at 03:41; B0 final keeps running from the old pipe). mkdir lock per model -> no duplicates.
cd "$(dirname "$0")"; source procs14.sh
W=${1:?}
for m in B1 F0 G0 F1 G1 B2 F2; do
  n=c14${m:0:1}; n=${n,,}_s${m:1:1}
  until grep -q "DONE\|FAILED" logs/run_$m.txt 2>/dev/null; do sleep 20; done; grep -q "DONE c14" logs/run_$m.txt || continue
  [ -f data/eval_s/${n}_final.json ] && continue
  mkdir logs/lock_final_$n 2>/dev/null || continue
  P=$(nfree final$W); echo "[$(date +%T)] w$W final $n (procs $P)"
  python eval14.py --student data/$n.pt --name $n --set final --procs $P > logs/eval_${n}_final.txt 2>&1 || echo "final failed $n"
  echo "[$(date +%T)] w$W final $n done"
done
echo 0 > logs/procs_final$W.txt
if [ "$W" = "1" ]; then
  until [ -f data/eval_s/c14b_s0_final.json ]; do sleep 20; done
  for n in c14r_s0 c14b_s0 c14b_s1 c14b_s2; do P=$(nfree final$W); MODELS="$n=data/$n.pt" PROCS=$P bash gen_eval11.sh > /dev/null; echo "[$(date +%T)] gen $n done"; done
  echo 0 > logs/procs_final$W.txt
fi
echo "[$(date +%T)] W$W FINAL PIPE DONE"
