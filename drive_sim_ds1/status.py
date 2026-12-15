"""python status.py PHASE "detail" "eta" [latest_log] -> status.json (+ log tail of latest_log, last 25 lines)."""
import json, os, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
f = 'status.json'
s = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
s.update(phase=sys.argv[1], detail=sys.argv[2], updated=time.strftime('%Y-%m-%d %H:%M:%S'), eta=sys.argv[3] if len(sys.argv) > 3 else '',
         resume='cd /c/Users/a3162/drive_sim_project/drive_sim_ds1 && nohup bash pipe_ds1.sh > logs/pipe_nohup.txt 2>&1 &   (끝난 단계는 건너뜀)')
if len(sys.argv) > 4 and sys.argv[4]:
    s['latest_log'] = sys.argv[4]
lg = s.get('latest_log')
if lg and os.path.exists(lg):
    s['log_tail'] = open(lg, encoding='utf-8', errors='replace').read().splitlines()[-25:]
s.setdefault('started', time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(s, open(f + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(f + '.tmp', f)
