#!/bin/bash
# every 5 min: warn if status.json is older than 6 min or a training log has not grown for 10 min while running
cd "$(dirname "$0")"
while [ ! -f logs/ALL_DONE ]; do
  now=$(date +%s)
  age=$(( now - $(stat -c %Y status.json 2>/dev/null || echo 0) ))
  [ $age -gt 360 ] && echo "[$(date +%T)] WARN status.json stale ${age}s" >> logs/watchdog.txt
  for s in 0 1 2; do
    r=logs/run_r1_s$s.txt; f=logs/r1_s${s}_train.txt
    if [ -f $r ] && ! grep -qE "DONE|FAILED" $r && [ -f $f ]; then a=$(( now - $(stat -c %Y $f) )); [ $a -gt 600 ] && echo "[$(date +%T)] WARN r1_s$s log silent ${a}s" >> logs/watchdog.txt; fi
    [ -f $r ] && grep -q FAILED $r && echo "[$(date +%T)] ALERT r1_s$s FAILED" >> logs/watchdog.txt
  done
  ls logs/evalfail_* >/dev/null 2>&1 && echo "[$(date +%T)] ALERT eval failure: $(ls logs/evalfail_*)" >> logs/watchdog.txt
  echo "[$(date +%T)] ok age ${age}s" >> logs/watchdog.txt
  sleep 300
done
