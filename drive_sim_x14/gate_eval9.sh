#!/bin/bash
# Gate evaluation (x9): dev scen 900050..099 (all families, 50 each), uns 900000..049, clo dev extension 905000..905149 (150, cyc9: more
# turnaround episodes so barrier contacts can be detected), and (NIGHT=1) fixed suites + persbig. Exit codes checked.
# Usage: NIGHT=1 bash gate_eval9.sh NAME CKPT PROCS LOGDIR
cd "$(dirname "$0")"
N=$1; C=$2; P=${3:-12}; L=${4:-logs}
python scen_eval.py --student "$C" --name "$N" --suite scen --scen_seed0 900050 --procs $P > $L/gate_${N}_a.txt 2>&1 || { echo "gate eval A failed ($N)"; exit 1; }
python scen_eval.py --student "$C" --name "$N" --suite scen --scen_seed0 900000 --fams uns --procs $P > $L/gate_${N}_b.txt 2>&1 || { echo "gate eval B failed ($N)"; exit 1; }
python scen_eval.py --student "$C" --name "${N}_ext" --suite scen --scen_seed0 905000 --n_scen 150 --fams clo --procs $P > $L/gate_${N}_e.txt 2>&1 || { echo "gate eval E failed ($N)"; exit 1; }
if [ "${NIGHT:-1}" = "1" ]; then
python scen_eval.py --student "$C" --name "$N" --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P > $L/gate_${N}_c.txt 2>&1 || { echo "gate eval C failed ($N)"; exit 1; }
fi
echo "gate eval $N done $(date +%T)"
