#!/bin/bash
# Phase B gate: poll every 2 min until BOTH e1 and d1 have logs/ALL_DONE (status loop keeps status.json fresh), then exit 0.
cd "$(dirname "$0")"
S=..
echo "wait_d1|GO d2 뒤|e1·d1 기다림 + 메인 세션 GO d2 필요 (HOLD: d1 BASE 의심)" > logs/phase.txt
ps -ef | grep -v grep | grep -q "status_loop.sh$" || (nohup bash status_loop.sh > /dev/null 2>&1 &)
while [ ! -f $S/drive_sim_e1/logs/ALL_DONE ] || [ ! -f $S/drive_sim_d1/logs/ALL_DONE ]; do sleep 120; done
echo "[$(date '+%F %T')] e1 and d1 ALL_DONE seen" >> logs/wait_b.txt
echo "hold_go||e1·d1 끝남. 메인 세션 GO d2 기다림 (d1 BASE 의심, 학습 보류)" > logs/phase.txt
