#!/bin/bash
# status heartbeat + 20-min watchdog: if no log/data file changed for 20 min while the pipe is not done -> status 'stalled?'
cd "$(dirname "$0")"
while true; do
  grep -q "PIPE DONE\|FAILED" logs/pipe_d1.txt 2>/dev/null && break
  new=$(find logs data -newermt "-20 minutes" -type f 2>/dev/null | head -1)
  ph=$(python -c "import json;print(json.load(open('status.json',encoding='utf-8'))['phase'])")
  det=$(ls -t logs/*_train.txt logs/gen_*.txt logs/eval_*.txt 2>/dev/null | head -1)
  if [ -z "$new" ]; then python status.py "$ph" "경고: 20 분 동안 파일 변화 없음 (멈춤?) 최근 로그 $det" ""; else
    python -c "
import json,time;s=json.load(open('status.json',encoding='utf-8'));s['updated']=time.strftime('%Y-%m-%d %H:%M:%S');s['latest_log']='$det'
json.dump(s,open('status.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)"; fi
  sleep 240
done
