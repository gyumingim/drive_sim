"""Stage 0: clean rerun (ds_inject installed, no ghosts) vs the existing EVAL-R2 json, run by run. Exit 0 iff identical.
python repro.py NEW.json OLD.json  -> appends to logs/repro.json"""
import json, sys, time, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
a = json.load(open(sys.argv[1], encoding='utf-8')); b = json.load(open(sys.argv[2], encoding='utf-8'))
n = same = 0; diff = []
for sl, d in a['sets'].items():
    old = {r['seed']: r for r in b['sets'][sl]['per_seed']}
    for r in d['per_seed']:
        o = old[r['seed']]; n += 1
        ok = r['out'] == o['out'] and r['m'].get('steps') == o['m'].get('steps') and all(abs(float(r['m'][k] or 0) - float(o['m'][k] or 0)) < 1e-9 for k in r['m'] if k in o['m'])
        same += ok
        if not ok:
            diff.append(dict(slice=sl, seed=r['seed'], new=r['out'], old=o['out'], steps_new=r['m'].get('steps'), steps_old=o['m'].get('steps')))
rep = dict(checked=time.strftime('%Y-%m-%d %H:%M:%S'), new=sys.argv[1], old=sys.argv[2], old_created=b.get('created'), n=n, identical=same, diff=diff[:20])
R = json.load(open('logs/repro.json', encoding='utf-8')) if os.path.exists('logs/repro.json') else []
R.append(rep); json.dump(R, open('logs/repro.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps({k: rep[k] for k in ('new', 'n', 'identical')}), 'first diffs', diff[:3])
sys.exit(0 if same == n else 1)
