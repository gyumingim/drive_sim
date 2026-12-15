"""Failure categories of a driver on a night eval set (default r4 on pers-300), with the expert's outcome on the same seed.
python night/rca.py [driver] [set]  -> prints tables, writes night/rca_<driver>_<set>.json"""
import sys, json, collections
sys.path.insert(0, 'night')
from night_eval import outcome

drv = sys.argv[1] if len(sys.argv) > 1 else 'r4'; st = sys.argv[2] if len(sys.argv) > 2 else 'pers'
D = json.load(open(f'night/eval/{drv}.json', encoding='utf-8'))['sets'][st]['per_seed']
X = {r['seed']: r for r in json.load(open('night/eval/expert.json', encoding='utf-8'))['sets'][st]['per_seed']}
R3 = {r['seed']: r for r in json.load(open('night/eval/r3.json', encoding='utf-8'))['sets'][st]['per_seed']}
scen = lambda r: next((t.split(': ')[1] for t in (r['tags'] or []) if t.startswith('위험 상황')), '없음')
rows = []
for r in D:
    o = outcome(r['m'])
    if o == 'ok':
        continue
    c = r['ctx'] or {}
    rows.append(dict(seed=r['seed'], out=o, scen=scen(r), why=c.get('why'), other=c.get('other'), turn=c.get('turn'), pos=c.get('pos'),
                     light=c.get('light'), v=c.get('v'), expert=outcome(X[r['seed']]['m']), r3=outcome(R3[r['seed']]['m'])))
print(f'{drv} on {st}: {len(rows)} failures of {len(D)}')
for key in ['out', 'scen', 'why', 'other', 'turn', 'pos', 'light', 'expert']:
    print(key, collections.Counter(r[key] for r in rows).most_common())
print('fault collisions by (scen, why, turn, pos, light):')
for k, n in collections.Counter((r['scen'], r['why'], r['turn'], r['pos'], r['light']) for r in rows if r['out'] == 'fault').most_common():
    print(' ', n, k)
print('timeouts by (scen, turn, pos, light):')
for k, n in collections.Counter((r['scen'], r['turn'], r['pos'], r['light']) for r in rows if r['out'] == 'timeout').most_common():
    print(' ', n, k)
print('scenario counts in set:', collections.Counter(scen(r) for r in D).most_common())
json.dump(rows, open(f'night/rca_{drv}_{st}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
