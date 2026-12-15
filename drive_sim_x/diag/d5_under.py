import json, numpy as np, collections
for f in ['obs50_held_s1', 'obs50_train_s1', 'obs50_train_noobj']:
    res = json.load(open(f'diag/{f}.json')); G = collections.defaultdict(list)
    for r in res:
        z = eval(r['zone']) if isinstance(r['zone'], str) else r['zone']; p = eval(r['params']) if isinstance(r['params'], str) else r['params']
        b0 = z['s0'] + 1; back = b0 + 12; front = z['s1'] - 15
        tr = [t for t in r['tr'] if back - 2 <= t[0] <= front]
        if not tr: G[(p['kind'], 'curve' if p['R'] else 'straight', 'never reached zone')].append((0, r['ok'])); continue
        G[(p['kind'], 'curve' if p['R'] else 'straight')].append((min(t[2] for t in tr), r['ok'], max(t[1] for t in tr), p['shift']))
    print(f)
    for k, v in sorted(G.items()):
        a = np.array([x[:2] for x in v], float)
        print('   ', k, 'n', len(v), 'ok', int(a[:, 1].sum()), 'worst lat-vs-bypass in zone: median', round(float(np.median(a[:, 0])), 2), 'min', round(float(a[:, 0].min()), 2),
              ('| median max lat_nom %.2f vs shift %.2f' % (np.median([x[2] for x in v]), np.median([x[3] for x in v]))) if len(v[0]) > 2 else '')
