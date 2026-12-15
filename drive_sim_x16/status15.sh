#!/bin/bash
# cyc15 status loop: status.json every 60 s (phase, latest pipe lines, eval files, procs); stops when logs/ALL_DONE exists
cd "$(dirname "$0")"
while [ ! -f logs/ALL_DONE ]; do
  python - <<'PY'
import json, os, time, glob
def tail(f, n=3):
    try: return open(f, encoding='utf-8', errors='replace').read().strip().splitlines()[-n:]
    except Exception: return []
st = dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'), cycle=15, train=tail('logs/pipe15_train.txt', 4), q1=tail('logs/evalq15_w1.txt', 2), q2=tail('logs/evalq15_w2.txt', 2),
          post=tail('logs/pipe15_post.txt', 3), trained=sorted(os.path.basename(f) for f in glob.glob('data/c15*_s?.pt')),
          evals=sorted(os.path.basename(f) for f in glob.glob('data/eval_s/*.json')), procs={os.path.basename(f): open(f).read().strip() for f in glob.glob('logs/procs_*.txt')})
json.dump(st, open('status.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
PY
  sleep 60
done
