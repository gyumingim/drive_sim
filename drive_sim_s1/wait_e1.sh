#!/bin/bash
# PHASE A -> B gate: poll e1 ALL_DONE (read-only), refresh status.json every 4 min.
cd "$(dirname "$0")"
E1=../drive_sim_e1
while [ ! -f $E1/logs/ALL_DONE ]; do
  d=$(python -c "import json;s=json.load(open('$E1/status.json',encoding='utf-8'));print(s.get('phase',''),'-',s.get('detail','')[:80])" 2>/dev/null)
  python status.py A_wait_e1 "PHASE A 코드 끝, e1 기다림 (e1: $d)" "e1 ALL_DONE 뒤 PHASE B"
  sleep 240
done
python status.py B_start "e1 ALL_DONE 확인 → PHASE B 시작 준비" ""
echo "E1 DONE $(date +%T)"
