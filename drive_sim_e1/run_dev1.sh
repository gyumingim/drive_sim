#!/bin/bash
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
ALL="EXPERT_FIX_E1_MUTUAL=1 EXPERT_FIX_E1_PEEK=1 EXPERT_FIX_E1_EQSTOP=1 EXPERT_FIX_E1_UNJAM=1 EXPERT_FIX_E1_PEDPASS=1 EXPERT_FIX_E1_VIOL=1 EXPERT_FIX_E1_GYIELD=1 EXPERT_FIX_E1_BUDGET=1"
python status.py dev "DEV baseline (flags off)" "~10 min"
true
python status.py dev "DEV all flags on" "~10 min"
[ -f dev/all2.json ] || env $ALL python dev_eval.py --name all2 > logs/dev_all2.txt 2>&1; echo "dev all2 exit $?" >> logs/pipe.txt
python status.py dev "DEV round 2 done"
