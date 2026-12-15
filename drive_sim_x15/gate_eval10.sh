#!/bin/bash
# cyc10 gate eval, scen part: dev 900050..099 (6 fams), uns 900000..049, clo ext 905000..149.  NIGHT=1 also runs the fixed suites.
# Usage: [NIGHT=0] bash gate_eval10.sh NAME CKPT PROCS
cd "$(dirname "$0")"
N=$1; C=$2; P=${3:-8}; L=logs
python scen_eval.py --student "$C" --name "$N" --suite scen --scen_seed0 900050 --procs $P > $L/gate_${N}_a.txt 2>&1 || { echo "gate A failed ($N)"; exit 1; }
python scen_eval.py --student "$C" --name "$N" --suite scen --scen_seed0 900000 --fams uns --procs $P > $L/gate_${N}_b.txt 2>&1 || { echo "gate B failed ($N)"; exit 1; }
python scen_eval.py --student "$C" --name "${N}_ext" --suite scen --scen_seed0 905000 --n_scen 150 --fams clo --procs $P > $L/gate_${N}_e.txt 2>&1 || { echo "gate E failed ($N)"; exit 1; }
if [ "${NIGHT:-0}" = "1" ]; then
python scen_eval.py --student "$C" --name "$N" --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P > $L/gate_${N}_c.txt 2>&1 || { echo "gate C failed ($N)"; exit 1; }
fi
echo "gate eval $N done $(date +%T)"
