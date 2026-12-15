#!/bin/bash
# FINAL frozen evaluation (prepared, not run). Fresh seeds 900100..900299 (200 per family, never looked at; obs >= 900100..149
# required). 900000..049 = dev, 900050..099 = dev (used for diagnosis + range choices since cycle 2) -> not reported as held-out.
# Runs with the drive_sim_x7 code (= x5 scen + stop_done bit; students without the bit/nav run as before) (superset: fixed turn-around expert; students without nav tokens behave as in drive_sim_x,
# checked by run_s4.sh's init_x5 control). Results: data/eval_s/<name>_final.json (set names scen_<fam>_test).
# Usage (from drive_sim_x7/): MODELS="s2=../drive_sim_x/data/student_s2.pt s3=../drive_sim_x/data/student_s3.pt s4=data/student_s4.pt" \
#        PROCS=12 bash final_eval.sh > data/final_eval.txt 2>&1
set -e
cd "$(dirname "$0")"
P=${PROCS:-12}
N=${N_SCEN:-200}
S0=900100
echo "[$(date +%T)] expert"
python scen_eval.py --student '' --name expert_final --suite scen --scen_seed0 $S0 --n_scen $N --procs $P 2>&1 | grep -E "EVAL|Error|Trace" || true
for m in $MODELS; do
  n=${m%%=*}; f=${m#*=}
  [ -f "$f" ] || { echo "missing $f"; continue; }
  echo "[$(date +%T)] $n ($f)"
  python scen_eval.py --student "$f" --name ${n}_final --suite scen --scen_seed0 $S0 --n_scen $N --procs $P 2>&1 | grep -E "EVAL|Error|Trace" || true
done
echo "[$(date +%T)] FINAL EVAL DONE"
