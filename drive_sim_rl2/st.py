"""python st.py PHASE STEP NOTE [ETA]  -> updates status.json {phase, detail, updated (ISO), eta} (keeps 'started')"""
import json, sys, time, os
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'status.json'); d = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
now = time.strftime('%Y-%m-%dT%H:%M:%S')
d.setdefault('started', now)
d.update(phase=sys.argv[1], step=sys.argv[2], note=sys.argv[3], detail=f'{sys.argv[2]} | {sys.argv[3]}', eta=sys.argv[4] if len(sys.argv) > 4 else '-', updated=now)
json.dump(d, open(f, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
