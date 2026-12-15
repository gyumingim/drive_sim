#!/bin/bash
# every 5 min: warn if status.json is stale (> 6 min), a running training log is silent > 10 min, or a failure marker exists.
cd "$(dirname "$0")"
while [ ! -f logs/ALL_DONE ]; do
  now=$(date +%s); age=$(( now - $(stat -c %Y status.json 2>/dev/null || echo 0) ))
  [ $age -gt 360 ] && echo "[$(date +%T)] WARN status.json stale ${age}s" >> logs/watchdog.txt
  for s in 3 4 5; do
    r=logs/run_r2_s$s.txt; f=logs/r2_s${s}_train.txt
    if [ -f $r ] && ! grep -qE "DONE|FAILED" $r && [ -f $f ]; then a=$(( now - $(stat -c %Y $f) )); [ $a -gt 600 ] && echo "[$(date +%T)] WARN r2_s$s log silent ${a}s" >> logs/watchdog.txt; fi
    [ -f $r ] && grep -q FAILED $r && echo "[$(date +%T)] ALERT r2_s$s FAILED" >> logs/watchdog.txt
  done
  ls logs/evalfail_* >/dev/null 2>&1 && echo "[$(date +%T)] ALERT eval failure: $(ls logs/evalfail_*)" >> logs/watchdog.txt
  grep -q FAILED logs/pipe_r2.txt 2>/dev/null && echo "[$(date +%T)] ALERT pipe FAILED" >> logs/watchdog.txt
  echo "[$(date +%T)] ok age ${age}s gpu $(nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null)" >> logs/watchdog.txt
  sleep 300
done
