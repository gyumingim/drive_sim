#!/bin/bash
# PHASE B (resumable): core data (12 procs) || distractor test on r2 (4 procs) -> then expert personality check on the fixed code.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8; set -a; . ./e1flags.env; set +a
L=logs/pipe_b.txt
python status.py B_data "PHASE B: 새 자료 (core) 만들기 + 방해물 시험" "~03:30"
( [ -f data/dis/dis_r2.json ] || python d1dis.py --students ../drive_sim_r2/data/r2_s3.pt,../drive_sim_r2/data/r2_s4.pt,../drive_sim_r2/data/r2_s5.pt --names r2_s3,r2_s4,r2_s5 --out data/dis/dis_r2.json --procs 4 > logs/dis_r2.txt 2>&1; echo "[$(date +%T)] dis rc=$?" >> $L
  [ -f data/pers/pers_check_e1.json ] || python d1pers_check.py --out data/pers/pers_check_e1.json --procs 4 > logs/pers_check_e1.txt 2>&1; echo "[$(date +%T)] pers rc=$?" >> $L ) &
D=$!
P=12 bash pipe_gen_d1.sh core; echo "[$(date +%T)] core rc=$?" >> $L
wait $D
echo "[$(date +%T)] PHASE B DONE" >> $L
