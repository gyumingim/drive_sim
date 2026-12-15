#!/bin/bash
# every 4 min: append the newest eval progress line to status.json detail; exits when the pipeline finished or failed
cd "$(dirname "$0")"
while true; do
  [ -f logs/PIPE_DONE ] && exit 0
  ph=$(python -c "import json;print(json.load(open('status.json',encoding='utf-8'))['phase'])")
  case "$ph" in failed|regress_failed|evals_done) exit 0;; esac
  f=$(ls -t logs/progress_*.txt 2>/dev/null | head -1)
  if [ -n "$f" ]; then python status.py "$ph" "$(basename $f .txt): $(cat $f)" "see logs/pipe.txt"; fi
  sleep 240
done
