"""python st.py PHASE STEP NOTE [ETA]  -> updates status.json (keeps 'started' and extra keys)"""
import json, sys, time, os
f = 'status.json'; d = json.load(open(f)) if os.path.exists(f) else {}
now = time.strftime('%Y-%m-%d %H:%M:%S')
d.setdefault('started', now)
d.update(phase=sys.argv[1], step=sys.argv[2], note=sys.argv[3], eta=sys.argv[4] if len(sys.argv) > 4 else '-', updated=now)
json.dump(d, open(f, 'w'), indent=1, ensure_ascii=False)
