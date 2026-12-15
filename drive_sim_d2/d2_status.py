"""write status.json {phase, detail, updated, eta, resume}: python d2_status.py PHASE DETAIL ETA"""
import json, sys, time
json.dump(dict(phase=sys.argv[1], detail=sys.argv[2], eta=sys.argv[3] if len(sys.argv) > 3 else '', updated=time.strftime('%Y-%m-%d %H:%M:%S'),
               resume='cd S/drive_sim_d2 && bash pipe_d2.sh   (S = scratchpad; Phase B: finished steps skipped, trainings resume from .ckpt). Phase A only: bash wait_b.sh'),
          open('status.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
