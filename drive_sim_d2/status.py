"""write status.json {phase, detail, updated, eta}: python status.py PHASE DETAIL ETA"""
import json, sys, time
json.dump(dict(phase=sys.argv[1], detail=sys.argv[2], eta=sys.argv[3] if len(sys.argv) > 3 else '', updated=time.strftime('%Y-%m-%d %H:%M:%S')),
          open('status.json', 'w', encoding='utf-8'), ensure_ascii=False)
