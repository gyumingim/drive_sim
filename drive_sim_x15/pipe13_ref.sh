#!/bin/bash
# cyc13 references during training: s10 gate + gen11, then finals for s10, expert, s9 (P procs)
cd "$(dirname "$0")"
P=${PROCS:-4}
python eval13.py --student data/student_s10.pt --name s10 --set gate --procs $P > logs/eval_s10_gate.txt 2>&1 || { echo "ref gate failed"; exit 1; }
echo "[$(date +%T)] gate eval s10 done"; tail -n 1 logs/eval_s10_gate.txt | cut -c1-300
MODELS="s10=data/student_s10.pt" PROCS=$P bash gen_eval11.sh
echo "[$(date +%T)] gen s10 done"
for m in s10=data/student_s10.pt expert= s9=data/student_s9.pt; do
  n=${m%%=*}; f=${m#*=}
  python eval13.py --student "$f" --name $n --set final --procs $P > logs/eval_${n}_final.txt 2>&1 || echo "final failed $n"
  echo "[$(date +%T)] final $n done"
done
echo "[$(date +%T)] REF PIPE DONE"
