#!/bin/bash
# rl2 post chain (runs even if the agent is handed back): waits for the pipeline's table/decision, then policy-movement summary and viewer export.
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
L=logs/post_rl2.txt
until grep -q "PIPE DONE" logs/pipe_rl2.txt 2>/dev/null; do
  if grep -q "FAILED" logs/pipe_rl2.txt 2>/dev/null; then echo "[$(date +%T)] pipeline FAILED -> post chain stops" >> $L; exit 1; fi
  sleep 60
done
echo "[$(date +%T)] pipe done -> post" >> $L
python policy_move.py > logs/policy_move_out.txt 2>&1; echo "[$(date +%T)] policy_move exit $?" >> $L
python export_rl2.py --n 20 --procs 12 > logs/export_rl2.txt 2>&1; echo "[$(date +%T)] export_rl2 exit $?" >> $L
echo "[$(date +%T)] POST DONE (remaining: RESULT.md, independent check, ALL_DONE)" >> $L
echo "post|+30m|자동 단계 끝 (표·판정·장면 보기). 남은 것: RESULT.md, 독립 검사, ALL_DONE" > logs/phase.txt
