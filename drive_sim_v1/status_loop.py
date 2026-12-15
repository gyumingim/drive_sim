"""Write status.json every 4 min from the latest logs until logs/ALL_DONE2 exists."""
import json, os, time, glob
def tail(f):
    try: return [l.strip() for l in open(f, encoding='utf-8', errors='ignore') if l.strip() and 'warn' not in l.lower()][-1][:160]
    except Exception: return ''
while not os.path.exists('logs/ALL_DONE2'):
    parts = [f'{os.path.basename(f)}: {tail(f)}' for f in sorted(glob.glob('logs/gen_*.log') + glob.glob('logs/train_*.log') + glob.glob('logs/eval*.log'), key=os.path.getmtime)[-3:]]
    json.dump(dict(phase='phase2', detail=' | '.join(parts), updated=time.strftime('%Y-%m-%d %H:%M:%S'), eta='see logs'), open('status.json', 'w'), ensure_ascii=False)
    time.sleep(240)
