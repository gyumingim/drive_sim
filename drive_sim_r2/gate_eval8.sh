#!/bin/bash
# Gate evaluation (x8): dev scen 900050..099 (all families), uns 900000..049, fixed suites + persbig. Full logs, exit codes checked.
# Usage: bash gate_eval8.sh NAME CKPT PROCS LOGDIR
cd "$(dirname "$0")"
N=$1; C=$2; P=${3:-12}; L=${4:-logs}
python scen_eval.py --student "$C" --name "$N" --suite scen --scen_seed0 900050 --procs $P > $L/gate_${N}_a.txt 2>&1 || { echo "gate eval A failed ($N)"; exit 1; }
python scen_eval.py --student "$C" --name "$N" --suite scen --scen_seed0 900000 --fams uns --procs $P > $L/gate_${N}_b.txt 2>&1 || { echo "gate eval B failed ($N)"; exit 1; }
python scen_eval.py --student "$C" --name "$N" --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P > $L/gate_${N}_c.txt 2>&1 || { echo "gate eval C failed ($N)"; exit 1; }
echo "gate eval $N done $(date +%T)"
