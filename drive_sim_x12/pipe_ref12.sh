#!/bin/bash
# cyc12 references during training (4 procs): s10_ref12 gate scen part; finals 940000 expert, s10, s9
cd "$(dirname "$0")"
P=${PROCS:-4}
bash gate_eval10.sh s10_ref12 data/student_s10.pt $P || { echo "ref gate failed"; exit 1; }
echo "[$(date +%T)] gate eval s10_ref12 done"
MODELS="s10=data/student_s10.pt expert= s9=data/student_s9.pt" SEED0=940000 TAG=final12 PROCS=$P bash final_eval10.sh
echo "[$(date +%T)] REF PIPE DONE"
