#!/bin/bash
# e1 resumable pipeline (finished outputs are skipped). Steps: regression (old/new expert on EVAL-R1, INT-2) -> regress table
# -> EVAL-R2 (fixed expert + r2_s3/s4/s5) -> table. Exit codes are checked and logged in logs/pipe.txt.
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
( bash status_loop.sh & ) 
R2=../drive_sim_r2/data
NEW="$(python -c "import sets_e1;print(' '.join(f+'=1' for f in sets_e1.FLAGS))")"
run() {  # name suite student envflags
  local out=data/eval_s/$1_$2.json
  if [ -f $out ]; then echo "skip $1 $2"; return 0; fi
  python status.py "$2" "running $1 on $2" "~20-40 min"
  env $4 python evalset.py --suite $2 --student "$3" --name $1 --procs 12 > logs/eval_$1_$2.txt 2>&1; local rc=$?
  echo "[$(date +%T)] eval $1 $2 exit $rc" >> logs/pipe.txt
  if [ $rc -ne 0 ] || [ ! -f $out ]; then python status.py failed "eval $1 $2 exit $rc (logs/eval_$1_$2.txt)"; exit 1; fi
}
run exp_old evalr1 "" ""
run exp_old int2 "" ""
run exp_new evalr1 "" "$NEW"
run exp_new int2 "" "$NEW"
python regress_e1.py exp_old exp_new > logs/regress_out.txt 2>&1; rc=$?; echo "[$(date +%T)] regress exit $rc" >> logs/pipe.txt
if [ $rc -ne 0 ]; then python status.py regress_failed "regression rule failed (logs/regress_e1.md); EVAL-R2 not started"; exit 5; fi
if [ "${STOP_AFTER_REGRESS:-0}" = "1" ]; then python status.py regress_done "regression done; EVAL-R2 not started"; exit 0; fi
run expert evalr2 "" "$NEW"
for k in 3 4 5; do run r2_s$k evalr2 "$R2/r2_s$k.pt" "$NEW"; done
python table_e1.py > logs/table_e1_out.txt 2>&1; echo "[$(date +%T)] table exit $?" >> logs/pipe.txt
python status.py evals_done "all evaluations done; report next"
touch logs/PIPE_DONE
