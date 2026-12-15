#!/bin/bash
# watchdog heartbeat: status.json every 5 min until logs/ALL_DONE exists. Phase from logs/phase.txt ("PHASE|ETA").
cd "$(dirname "$0")"
while [ ! -f logs/ALL_DONE ]; do
  PH=$(cut -d'|' -f1 logs/phase.txt 2>/dev/null); ETA=$(cut -d'|' -f2 logs/phase.txt 2>/dev/null)
  TR=$(for f in logs/c14?_s?_train.txt; do [ -f $f ] && echo -n "$(basename $f _train.txt):$(tail -c 400 $f | grep -o 'steps": [0-9]*' | tail -1) "; done)
  PL=$(for f in logs/pipe14_*.txt; do [ -f $f ] && echo -n "$(basename $f .txt): $(tail -n 1 $f | cut -c1-90) ; "; done)
  python st.py "${PH:-running}" "train: ${TR:-none}" "${PL:-}" "${ETA:-05:30}"
  sleep 300
done
python st.py done "cycle 14 finished" "see RESULT.md" "-"
