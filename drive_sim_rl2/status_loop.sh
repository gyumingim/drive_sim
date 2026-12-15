#!/bin/bash
# every 2 min: status.json {phase, detail, updated, eta} from the logs. Stops when logs/ALL_DONE exists.
cd "$(dirname "$0")"
while [ ! -f logs/ALL_DONE ]; do
  det=""
  for s in 0 1 2; do
    f=logs/r1_s${s}_train.txt
    if [ -f $f ]; then st=$(grep -o '"step": [0-9]*' $f | tail -1 | grep -o '[0-9]*'); vl=$(grep -o '"val_loss": [0-9.]*' $f | tail -1 | grep -o '[0-9.]*$'); det="$det s$s step ${st:-load} val ${vl:--};"; fi
  done
  ev=$(ls data/eval_s/*_evalr1.json 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')
  ph=train; [ -f logs/pipe_post.txt ] && grep -q "table done" logs/pipe_post.txt && ph=report
  python status.py "$ph" "$det evals: $ev / resume: cd drive_sim_r1 && bash pipe_train_gpu.sh; bash pipe_post.sh; bash pipe_train_r1b.sh; bash pipe_post_r1b.sh" "${ETA:-12:30}"
  sleep 120
done
