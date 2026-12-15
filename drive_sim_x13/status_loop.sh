#!/bin/bash
# writes status.json every 5 min from pipeline logs until the gate pipe is done (watchdog heartbeat)
cd "$(dirname "$0")"
while true; do
  TR=$(for f in logs/c12?_s?_train.txt; do [ -f $f ] && echo -n "$(basename $f _train.txt):$(grep -c '"epoch"' $f)ep/$(tail -c 300 $f | grep -o 'steps": [0-9]*' | tail -1) "; done)
  RF=$(tail -n 2 logs/pipe_ref12.txt 2>/dev/null | tr '\n' ' ' | cut -c1-160)
  GT=$(tail -n 2 logs/pipe_gate12.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)
  PH=3-train; grep -q "TRAIN PIPE DONE" logs/pipe_train12.txt 2>/dev/null && PH=4-gate-final
  python st.py $PH "train: $TR" "ref: $RF | gate: $GT" "~23:40 evals done"
  grep -q "GATE PIPE DONE" logs/pipe_gate12.txt 2>/dev/null && break
  sleep 300
done
