#!/bin/bash
# cyc10 reference evals while training runs (4 procs): s2_ref10 gate scen part; final 920000 expert (labels x9 / fix10), s2, s8s0; 910000 s8s0, s2
cd "$(dirname "$0")"
bash gate_eval10.sh s2_ref10 ../drive_sim_x/data/student_s2.pt 4 || exit 1
bash gate_eval10.sh s8s0_ref10 ../drive_sim_x9/data/s8s0.pt 4 || exit 1
MODELS="expert= s2=../drive_sim_x/data/student_s2.pt s8s0=../drive_sim_x9/data/s8s0.pt" PROCS=4 bash final_eval10.sh || exit 1
EXPERT_FIX10=1 MODELS="expertfix=" PROCS=4 bash final_eval10.sh || exit 1
MODELS="s8s0=../drive_sim_x9/data/s8s0.pt s2=../drive_sim_x/data/student_s2.pt expert=" SEED0=910000 TAG=cont10 PROCS=4 bash final_eval10.sh || exit 1
echo "[$(date +%T)] REF PIPE DONE"
