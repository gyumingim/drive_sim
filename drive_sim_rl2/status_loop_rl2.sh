#!/bin/bash
# every 2 min: status.json {phase, detail, updated, eta}; 20-min watchdog (no file written for 20 min -> 'STALL?'). Stops at logs/ALL_DONE.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
RES="cd drive_sim_rl2 && bash pipe_rl2.sh   (skips finished steps; RL resumes from data/rl_sK.ckpt, control from data/ctl_sK.pt.ckpt, evals skip existing jsons)"
while [ ! -f logs/ALL_DONE ]; do
  IFS='|' read -r ph eta note < logs/phase.txt 2>/dev/null
  det=""
  for K in 0 1 2; do f=logs/rl_s${K}_log.jsonl; [ -f $f ] && det="$det rl_s$K it $(grep -o '"it": [0-9]*' $f | tail -1 | grep -o '[0-9]*')/200;"; done
  f=logs/gen_ctl_d0.txt; [ -f $f ] && det="$det ctl_d0 $(grep -o '^[0-9]*/19200' $f | tail -1);"
  for K in 0 1 2; do f=logs/ctl_s${K}_train.txt; [ -f $f ] && det="$det ctl_s$K step $(grep -o '"step": [0-9]*' $f | tail -1 | grep -o '[0-9]*');"; done
  ev=$(ls data/eval_s/*_int2.json data/eval_s/{rl,ctl}_*_evalr1.json 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/.json//' | tr '\n' ' ')
  new=$(find logs data -newermt "-20 minutes" -type f 2>/dev/null | head -1)
  wd=""; [ -z "$new" ] && wd=" STALL? no file written for 20 min"
  [ -f logs/phase.txt ] && grep -q failed logs/phase.txt && wd="$wd FAILED (see logs/pipe_rl2.txt)"
  python status.py "${ph:-start}" "${note} |${det} | done evals: ${ev}${wd} | resume: $RES" "${eta}"
  sleep 120
done
python status.py done "ALL_DONE. RESULT.md" ""
