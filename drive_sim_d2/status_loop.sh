#!/bin/bash
# every 2 min: status.json {phase, detail, updated, eta, resume}. phase/eta/note from logs/phase.txt ("PHASE|ETA|NOTE"). Stops at logs/ALL_DONE.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
S=..
while [ ! -f logs/ALL_DONE ]; do
  IFS='|' read -r ph eta note < logs/phase.txt 2>/dev/null
  e1=$([ -f $S/drive_sim_e1/logs/ALL_DONE ] && echo done || echo running); d1=$([ -f $S/drive_sim_d1/logs/ALL_DONE ] && echo done || ([ -d $S/drive_sim_d1 ] && echo running || echo not-started))
  tr=$(ls -t logs/*_train.txt 2>/dev/null | head -1); st=""
  [ -n "$tr" ] && st="$(basename $tr): step $(grep -o '"step": [0-9]*' $tr | tail -1 | grep -o '[0-9]*$')"
  python d2_status.py "${ph:-start}" "${note} | e1 ${e1}, d1 ${d1} | ${st}" "${eta}"
  sleep 120
done
python d2_status.py done "ALL_DONE. RESULT.md" ""
