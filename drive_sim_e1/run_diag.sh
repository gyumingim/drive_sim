#!/bin/bash
# STEP 1: diagnosis runs (resumable: skips existing outputs). exit codes logged.
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
for s in evalr1 int2; do
  if [ -f diag/e1_fail_$s.json ]; then echo "skip $s"; continue; fi
  python status.py diag "diag $s running" "~10 min"
  python diag_e1.py --suite $s --procs 12 > logs/diag_$s.txt 2>&1; rc=$?
  echo "diag $s exit $rc" >> logs/pipe.txt
  [ $rc -ne 0 ] && { python status.py diag_failed "diag $s exit $rc (see logs/diag_$s.txt)"; exit $rc; }
done
python status.py diag_done "STEP 1 runs done; analysis next"
