"""Split clo turn-around episodes (dev 900050..099): python turnsplit.py EVAL.json [...]
classes: ok / stop-sign violation after the turn / barrier contact while reversing / collision during the turn / other."""
import json, sys, collections
for f in sys.argv[1:]:
    rows = [r for r in json.load(open(f, encoding='utf-8'))['sets']['scen_clo_test']['per_seed'] if r['det']['kind'] == 'turnaround']
    c = collections.Counter()
    for r in rows:
        ev = r['ctx'].get('events', []); col = [e for e in ev if str(e.get('type', '')).startswith('collision')]
        done = r['ctx'].get('mode') == 'drive' or any(e.get('label') == '방향 전환 완료' for e in ev)
        if r['out'] == 'ok': k = 'ok'
        elif r['out'] == 'red': k = 'stop-viol after turn'
        elif col and col[-1].get('other') == 'barrier': k = 'barrier contact (reversing)'
        elif col: k = 'collision during turn' if not done else 'collision after turn'
        else: k = r['out'] + (' after turn' if done else ' during turn')
        c[k] += 1
    print(f, len(rows), dict(c))
