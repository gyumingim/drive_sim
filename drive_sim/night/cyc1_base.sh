#!/bin/bash
# Cycle 1 step A: fixed-suite baseline (expert, r3, r4) on the same seeds used all night.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
WP=$(cat /proc/$$/winpid)
python night/status.py set 1 "기준선 평가 (선생님·r3·r4)" "21:10" night/cyc1_base.log "고정 평가 세트: 원래 100 · 새 도로 5×50 · 성격 많은 300 · 처음 보는 Y자/5갈래 각 50"
python night/status.py beat $WP &
python night/night_eval.py --drivers expert,r3=data/student_r3.pt,r4=data/student_r4.pt 2>&1 | grep -v -i "warn"
echo "[$(date +%T)] BASELINE DONE"
