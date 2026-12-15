"""write status.json: python status.py PHASE "detail" "eta" """
import json, sys, time
json.dump(dict(phase=sys.argv[1], detail=sys.argv[2], updated=time.strftime('%Y-%m-%d %H:%M:%S'), eta=sys.argv[3] if len(sys.argv) > 3 else '',
               resume='cd S/drive_sim_d1 && bash pipe_d1.sh   (S = scratchpad; finished steps are skipped; before e1 ALL_DONE: bash wait_e1.sh)'),
          open('status.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
