"""cyc12 final table (from final_table11.py; bases s9/s10, data vs ctl per seed, uns at-fault by situation type): python final_table10.py TAG MODEL[,MODEL..]  (reads data/eval_s/<model>_<TAG>.json) -> data/eval_s/table_<TAG>.json + logs/table_<TAG>.md
Columns: per family success (at-fault), turnaround ok/N, barrier/curb contacts (clo eps with collision_obj), post-turn stop-viol (turnaround eps out=red),
cusp overshoot of the last reverse segment over turnaround eps that reached it (mean / max, m, + = past the cusp; det.ov_last), at-fault total.
Paired exact McNemar: each model vs s2, vs s8s0, and fix vs ctl per training seed + arm sums."""
import json, sys, time, math
import numpy as np
from math import comb
E = 'data/eval_s/'
FAMS = ['rot', 'uns', 'obs', 'clo', 'aly', 'sch']
tag = sys.argv[1]; models = sys.argv[2].split(',')


def rows(m):
    d = json.load(open(f'{E}{m}_{tag}.json', encoding='utf-8'))
    return {f: d['sets'][f'scen_{f}_test']['per_seed'] for f in FAMS if f'scen_{f}_test' in d['sets']}, d


def mcnemar(a, b):
    """a, b: lists of bool success on the same seeds -> (only a, only b, two-sided exact p)"""
    x = sum(1 for p, q in zip(a, b) if p and not q); y = sum(1 for p, q in zip(a, b) if q and not p); n = x + y
    if n == 0:
        return x, y, 1.0
    k = min(x, y); p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return x, y, p


T = {}; R = {}
for m in models:
    try:
        r, d = rows(m)
    except FileNotFoundError:
        print('missing', m); continue
    R[m] = r; row = dict(ckpt=d.get('ckpt'), flags=d.get('flags'), created=d.get('created'), updated=d.get('updated'))
    for f, rr in r.items():
        row[f] = dict(n=len(rr), ok=sum(x['out'] == 'ok' for x in rr), fault=sum(x['out'] == 'fault' for x in rr))
    if 'clo' in r:
        c = r['clo']; ta = [x for x in c if (x['det'] or {}).get('kind') == 'turnaround']
        ov = [x['det']['ov_last'] for x in ta if 'ov_last' in x['det']]
        row['turn'] = dict(ok=sum(x['out'] == 'ok' for x in ta), n=len(ta), contacts=sum(x['m'].get('collision_obj', 0) > 0 for x in c),
                           post_red=sum(x['out'] == 'red' for x in ta), post_car=sum(x['out'] in ('fault', 'unavoid') and x['m'].get('collision_car', 0) > 0 and not x['m'].get('collision_obj', 0) for x in ta),
                           post_car_fault=sum(x['out'] == 'fault' and x['m'].get('collision_car', 0) > 0 and not x['m'].get('collision_obj', 0) for x in ta), ov_n=len(ov), ov_mean=round(float(np.mean(ov)), 3) if ov else None,
                           ov_max=round(float(np.max(ov)), 3) if ov else None, ov_gt_0_3=sum(o > 0.3 for o in ov))
    if 'uns' in r:
        row['uns_red'] = sum(x['out'] == 'red' for x in r['uns']); row['uns_viol_any'] = sum(x['m'].get('stop_viol', 0) > 0 for x in r['uns'])
        TY = {'일시정지(부도로)': 'minor_stop', '비보호 좌회전': 'unprot_left', '우선도로': 'priority', '4방향 일시정지': 'allstop'}
        by = {}
        for x in r['uns']:
            ty = TY.get(x['tags'][1], x['tags'][1]); b = by.setdefault(ty, dict(n=0, ok=0, fault=0)); b['n'] += 1; b['ok'] += x['out'] == 'ok'; b['fault'] += x['out'] == 'fault'
        row['uns_by_type'] = by
    row['fault_total'] = sum(row[f]['fault'] for f in r)
    T[m] = row


def succ(m, f):
    return [x['out'] == 'ok' for x in R[m][f]]


cmp = {}
for base in ('s9', 's10'):
    if base not in R:
        continue
    for m in R:
        if m == base:
            continue
        for f in FAMS:
            if f in R[m] and f in R[base]:
                assert [x['seed'] for x in R[m][f]] == [x['seed'] for x in R[base][f]]
                cmp[f'{m} vs {base} {f}'] = mcnemar(succ(m, f), succ(base, f))
for sd in (0, 1, 2):
    for ar in ('d',):
        a, b = f'c12{ar}_s{sd}', f'c12c_s{sd}'
        if a in R and b in R:
            for f in FAMS:
                if f in R[a] and f in R[b]:
                    cmp[f'{a} vs {b} {f}'] = mcnemar(succ(a, f), succ(b, f))
# arm summaries (mean +- half range over seeds)
arms = {}
for ar in ('d', 'c'):
    ms = [m for m in T if m.startswith(f'c12{ar}_s')]
    if not ms:
        continue
    def agg(get):
        v = []
        for m in ms:
            try:
                v.append(get(T[m]))
            except (KeyError, TypeError):
                pass
        v = [x for x in v if x is not None]
        return dict(mean=round(float(np.mean(v)), 3), min=min(v), max=max(v), vals=v) if v else None
    arms[dict(d='data', c='ctl')[ar]] = dict(models=ms, uns_fault=agg(lambda t: t['uns']['fault']), post_car_fault=agg(lambda t: t['turn']['post_car_fault']), turn_ok=agg(lambda t: t['turn']['ok']), contacts=agg(lambda t: t['turn']['contacts']),
                                             post_red=agg(lambda t: t['turn']['post_red']), post_car=agg(lambda t: t['turn']['post_car']),
                                             uns_red=agg(lambda t: t.get('uns_red')), uns_viol_any=agg(lambda t: t.get('uns_viol_any')), obs_fault=agg(lambda t: t['obs']['fault']),
                                             fault_total=agg(lambda t: t['fault_total']), **{f'{f}_ok': agg(lambda t, f=f: t[f]['ok']) for f in FAMS})
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), tag=tag, inputs=[f'{E}{m}_{tag}.json' for m in T], table=T, mcnemar=cmp, arms=arms)
json.dump(out, open(f'{E}table_{tag}.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=str)
L = [f'# table {tag} ({out["created"]})', '', '| model | rot | uns | obs | clo | aly | sch | turnaround | contacts | post-turn stop viol | post-turn car coll (fault) | uns stop viol | uns fault by type | fault total |', '|' + '---|' * 14]
for m, t in T.items():
    c = lambda f: f"{t[f]['ok']} ({t[f]['fault']})" if f in t else '-'
    tr = t.get('turn')
    L.append(f"| {m} | {c('rot')} | {c('uns')} | {c('obs')} | {c('clo')} | {c('aly')} | {c('sch')} | "
             + (f"{tr['ok']}/{tr['n']} | {tr['contacts']} | {tr['post_red']} | {tr['post_car']} ({tr['post_car_fault']}) | {t.get('uns_red')}" if tr else '- | - | - | - | -')
             + ' | ' + ' '.join(f"{k} {v['fault']}/{v['n']}" for k, v in sorted(t.get('uns_by_type', {}).items())) + f" | {t['fault_total']} |")
L += ['', '## McNemar (only first / only second, p)'] + [f'- {k}: {v[0]}/{v[1]} p={v[2]:.3g}' for k, v in cmp.items()]
L += ['', '## arms (mean, min-max over training seeds)'] + [f'- {a}: ' + ', '.join(f"{k} {v['mean']} [{v['min']}-{v['max']}]" for k, v in d.items() if isinstance(v, dict)) for a, d in arms.items()]
open(f'logs/table_{tag}.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
