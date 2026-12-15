#!/bin/bash
# Gate evaluation of one checkpoint (x6 code): dev scen 900050..099 (all families), uns 900000..049, fixed suites + persbig.
# Usage (from drive_sim_x6/): bash gate_eval.sh NAME CKPT [PROCS]   -> data/eval_s/NAME.json
cd "$(dirname "$0")"
P=${3:-12}
python scen_eval.py --student "$2" --name "$1" --suite scen --scen_seed0 900050 --procs $P 2>&1 | grep -E "Error|Trace" || true
python scen_eval.py --student "$2" --name "$1" --suite scen --scen_seed0 900000 --fams uns --procs $P 2>&1 | grep -E "Error|Trace" || true
python scen_eval.py --student "$2" --name "$1" --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P 2>&1 | grep -E "Error|Trace" || true
echo "gate eval $1 done $(date +%T)"
