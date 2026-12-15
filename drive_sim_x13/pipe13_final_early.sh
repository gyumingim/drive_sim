#!/bin/bash
# cyc13: run finals of already-trained checkpoints while the gate pipe is still busy (CPU idle after training); gate pipe skips existing finals
cd "$(dirname "$0")"
for n in c13c_s0 c13f_s0 c13c_s1; do
  python eval13.py --student data/$n.pt --name $n --set final --procs 8 > logs/eval_${n}_final.txt 2>&1 || echo "final failed $n"
  echo "[$(date +%T)] final $n done"
done
echo "[$(date +%T)] EARLY FINAL DONE"
