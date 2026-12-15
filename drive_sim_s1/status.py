"""write status.json: python status.py PHASE "detail" "eta" [latest_log]  (keeps other fields such as watchdog warnings)"""
import json, os, sys, time
f = 'status.json'
s = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
s.update(phase=sys.argv[1], detail=sys.argv[2], updated=time.strftime('%Y-%m-%d %H:%M:%S'), eta=sys.argv[3] if len(sys.argv) > 3 else '',
         resume='cd /c/Users/a3162/drive_sim_project/drive_sim_s1 && nohup bash pipe_s1.sh &   (끝난 단계는 건너뜀, 학습은 .ckpt 에서 이어감)')
if len(sys.argv) > 4:
    s['latest_log'] = sys.argv[4]
s.setdefault('started', time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(s, open(f + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(f + '.tmp', f)
