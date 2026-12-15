#!/bin/bash
# every 2 min: status.json {phase, detail, updated, eta}. phase/eta from logs/phase.txt ("PHASE|ETA|NOTE"); training progress from logs. Stops at logs/ALL_DONE.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
RES="cd drive_sim_r2 && bash pipe_r2.sh   (resumes: skips finished trainings/evals, continues partial trainings from .ckpt)"
while [ ! -f logs/ALL_DONE ]; do
  IFS='|' read -r ph eta note < logs/phase.txt 2>/dev/null
  det=""
  for s in 3 4 5; do
    f=logs/r2_s${s}_train.txt
    if [ -f $f ]; then st=$(grep -o '"step": [0-9]*' $f | tail -1 | grep -o '[0-9]*'); vl=$(grep -o '"val_loss": [0-9.]*' $f | tail -1 | grep -o '[0-9.]*$'); det="$det s$s step ${st:-load} val ${vl:--};"; fi
  done
  ev=$(ls data/eval_s/r2_*_evalr1.json 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')
  python status.py "${ph:-start}" "${note} |${det} | evals: ${ev} | resume: $RES" "${eta}"
  sleep 120
done
python status.py done "ALL_DONE. RESULT.md" ""
