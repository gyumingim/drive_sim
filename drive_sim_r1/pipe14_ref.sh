#!/bin/bash
# cyc14 references during training (4 procs): s10 gate + gen11, then R sanity (clo gate slice) as soon as R is trained
cd "$(dirname "$0")"
P=${PROCS:-4}
python eval14.py --student data/student_s10.pt --name s10 --set gate --procs $P > logs/eval_s10_gate.txt 2>&1 || { echo "ref gate failed"; exit 1; }
echo "[$(date +%T)] gate eval s10 done"; tail -n 1 logs/eval_s10_gate.txt | cut -c1-400
MODELS="s10=data/student_s10.pt" PROCS=$P bash gen_eval11.sh
echo "[$(date +%T)] gen s10 done"
until grep -q "DONE\|FAILED" logs/run_R0.txt 2>/dev/null; do sleep 20; done
python eval14.py --student data/c14r_s0.pt --name c14r_s0 --set rchk --procs $P > logs/eval_c14r_s0_rchk.txt 2>&1
echo "[$(date +%T)] R sanity: $(tail -n 1 logs/eval_c14r_s0_rchk.txt | cut -c1-300)"
echo "[$(date +%T)] REF PIPE DONE"
