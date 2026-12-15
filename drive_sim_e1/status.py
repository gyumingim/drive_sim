"""status.json writer: python status.py PHASE "detail" [eta]"""
import json, sys, time
RESUME = 'cd S/drive_sim_e1 && bash pipe_e1.sh   (S = scratchpad; finished steps are skipped)'
ph, det = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ''
eta = sys.argv[3] if len(sys.argv) > 3 else ''
json.dump(dict(phase=ph, detail=det, updated=time.strftime('%Y-%m-%d %H:%M:%S'), eta=eta, resume=RESUME), open('status.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
