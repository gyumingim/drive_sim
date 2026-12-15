#!/bin/bash
# cyc10: after training seed SD: gate scen part for c10f_sSD, c10c_sSD (P procs), gate verdicts, finals 920000 + 910000.
cd "$(dirname "$0")"
SD=${SEED:?}; P=${PROCS:-4}
until grep -q "seed $SD exits" logs/pipe_train.txt; do sleep 20; done
for N in c10f_s$SD c10c_s$SD; do
  [ -f data/$N.pt ] || { echo "missing data/$N.pt"; continue; }
  python st.py gate "$N" "gate scen part $N (seed$SD)" "~18:00"
  bash gate_eval10.sh $N data/$N.pt $P || { echo "gate eval failed $N"; continue; }
  { echo "== $N vs s2_ref10"; python gate_c10.py $N s2_ref10; echo "-- vs s8s0_ref10 (info)"; python gate_c10.py $N s8s0_ref10; } > logs/gate_c10_$N.txt 2>&1
  grep -E "^clo|SCEN_PART|GATE" logs/gate_c10_$N.txt
done
python st.py final "seed$SD" "final 920000 + 910000 for c10f_s$SD, c10c_s$SD" "~18:00"
MODELS="c10f_s$SD=data/c10f_s$SD.pt c10c_s$SD=data/c10c_s$SD.pt" PROCS=$P bash final_eval10.sh || echo "final failed"
MODELS="c10f_s$SD=data/c10f_s$SD.pt c10c_s$SD=data/c10c_s$SD.pt" SEED0=910000 TAG=cont10 PROCS=$P bash final_eval10.sh || echo "cont failed"
echo "[$(date +%T)] GATE PIPE DONE seed $SD"
