#!/bin/bash
# cyc15 watchdog: every 20 min, warns (logs/watchdog15.txt) if status.json is older than 5 min or no log file changed in 25 min
cd "$(dirname "$0")"
while [ ! -f logs/ALL_DONE ]; do
  now=$(date +%s); s=$(stat -c %Y status.json 2>/dev/null || echo 0); l=$(ls -t logs/*.txt | head -1); lm=$(stat -c %Y "$l")
  msg="ok"; [ $((now - s)) -gt 300 ] && msg="STATUS STALE $((now - s))s"; [ $((now - lm)) -gt 1500 ] && msg="$msg; NO LOG CHANGE $((now - lm))s ($l)"
  echo "[$(date +%T)] $msg" >> logs/watchdog15.txt
  sleep 1200
done
