import json, collections, sys
for n in ['s1_warm0','s1_iter0','s1_iter1','s1','expert']:
    d = json.load(open(f'data/eval_s/{n}.json', encoding='utf-8'))
    for st, v in d['sets'].items():
        if not ('obs' in st or 'clo' in st): continue
        rows = v.get('per_seed') or []
        rows = list(rows.values()) if isinstance(rows, dict) else rows
        if not rows:
            print(n, st, 'keys', list(v.keys())); continue
        c = collections.Counter(); ctxs = collections.Counter()
        for r in rows:
            c[r['out']] += 1
            if r.get('ctx'):
                cx = r['ctx']; ev = cx['events'][-1] if cx['events'] else {}
                ctxs[(r['out'], cx['mode'], cx['route'], ev.get('type'), ev.get('other'), 'rev' if cx['v'] < -0.05 else 'fwd' if cx['v'] > 0.05 else 'stop')] += 1
        print(n, st, dict(c)); 
        for k, q in ctxs.most_common(8): print('     ', q, k)
