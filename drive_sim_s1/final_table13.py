"""cyc13 final table: python final_table13.py  -> data/eval_s/table_final13.json + logs/table_final13.md
Reads data/eval_s/<m>_final.json for expert, s9, s10, c13c_s{0,1,2}, c13f_s{0,1,2}. Paired exact McNemar on at-fault (episode level)."""
import json, time, os
from math import comb
import numpy as np
E = 'data/eval_s/'
SL = ['rot', 'uns', 'uns_aw', 'obs', 'clo', 'aly', 'sch']
MODELS = ['s10', 'expert', 's9'] + [f'c13{a}_s{s}' for a in 'cf' for s in range(3)]


def mcn(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def load(m):
    d = json.load(open(f'{E}{m}_final.json', encoding='utf-8'))
    return d, {sl: {r['seed']: r for r in d['sets'][sl]['per_seed']} for sl in SL}


def faults(R, sls):
    return {(sl, s): R[sl][s]['out'] == 'fault' for sl in sls for s in R[sl]}


def pair(Ra, Rb, sls):
    fa, fb = faults(Ra, sls), faults(Rb, sls); assert set(fa) == set(fb)
    x = sum(fa[k] and not fb[k] for k in fa); y = sum(fb[k] and not fa[k] for k in fa)
    return dict(only_a=x, only_b=y, p=round(mcn(x, y), 4))


T = {}; RR = {}; inputs = {}
for m in MODELS:
    if not os.path.exists(f'{E}{m}_final.json'):
        print('missing', m); continue
    d, R = load(m); RR[m] = R; inputs[m] = dict(ckpt=d['ckpt'], created=d['created'], flags=d['flags'])
    row = {sl: dict(n=len(R[sl]), ok=sum(r['out'] == 'ok' for r in R[sl].values()), fault=sum(r['out'] == 'fault' for r in R[sl].values())) for sl in SL}
    c = d['sets']['clo']['summary']
    row['turn'] = dict(ok=c['turnaround_ok'], n=c['turnaround_n'], post_viol=c['postturn_viol'], post_car_fault=c['postturn_car_fault'])
    row['uns_fault_all'] = row['uns']['fault'] + row['uns_aw']['fault']; row['uns_ok_all'] = row['uns']['ok'] + row['uns_aw']['ok']
    row['fault_total'] = sum(row[sl]['fault'] for sl in SL)
    row['uns_by'] = {k: v for k, v in d['sets']['uns']['summary'].items() if k.startswith('by_')}
    if 's10' in RR and m != 's10':
        row['vs_s10_fault_all'] = pair(R, RR['s10'], SL); row['vs_s10_fault_uns'] = pair(R, RR['s10'], ['uns', 'uns_aw'])
    T[m] = row
ARM = {}
for a, nm in (('c', 'control'), ('f', 'feature')):
    ms = [f'c13{a}_s{s}' for s in range(3) if f'c13{a}_s{s}' in T]
    if not ms:
        continue
    def st(f):
        v = [f(T[m]) for m in ms]; return dict(mean=round(float(np.mean(v)), 1), lo=min(v), hi=max(v), vals=v)
    ARM[nm] = dict(models=ms, uns_fault_all=st(lambda r: r['uns_fault_all']), uns_fault_held=st(lambda r: r['uns']['fault']), uns_fault_aw=st(lambda r: r['uns_aw']['fault']),
                   uns_ok_all=st(lambda r: r['uns_ok_all']), aw_ok=st(lambda r: r['uns_aw']['ok']), post_viol=st(lambda r: r['turn']['post_viol']),
                   turn_ok=st(lambda r: r['turn']['ok']), fault_total=st(lambda r: r['fault_total']),
                   **{f'{sl}_ok': st(lambda r, sl=sl: r[sl]['ok']) for sl in SL})
FVC = {}
for sls, key in ((SL, 'all'), (['uns', 'uns_aw'], 'uns'), (['uns_aw'], 'uns_aw')):
    x = y = 0; per = []
    for s in range(3):
        f, c = f'c13f_s{s}', f'c13c_s{s}'
        if f in RR and c in RR:
            p = pair(RR[f], RR[c], sls); per.append(p); x += p['only_a']; y += p['only_b']
    FVC[key] = dict(per_seed=per, pooled_only_feature_fault=x, pooled_only_control_fault=y, p=round(mcn(x, y), 4))
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=inputs, table=T, arms=ARM, feature_vs_control=FVC)
json.dump(out, open(f'{E}table_final13.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
L = ['# cyc13 final (seeds 950000–; uns 500 held + 100 all-way 951000–; other families 200)', f'created {out["created"]}', '',
     '| model | rot | uns held /500 | all-way /100 | obs | clo | aly | sch | turnaround | post-turn viol | uns at-fault (held+aw) | at-fault total | vs s10 at-fault (only m / only s10, p) |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for m, r in T.items():
    v = r.get('vs_s10_fault_all'); vs = f"{v['only_a']}/{v['only_b']} p={v['p']}" if v else ''
    L.append(f"| {m} | " + ' | '.join(f"{r[sl]['ok']} ({r[sl]['fault']})" for sl in SL) + f" | {r['turn']['ok']}/{r['turn']['n']} | {r['turn']['post_viol']} | {r['uns_fault_all']} | {r['fault_total']} | {vs} |")
L += ['', '| arm | uns at-fault (600) | held /500 | all-way /100 | all-way ok | uns ok (600) | turnaround ok | post-turn viol | at-fault total |', '|---|---|---|---|---|---|---|---|---|']
fmt = lambda d: f"{d['mean']} [{d['lo']}–{d['hi']}]"
for nm, a in ARM.items():
    L.append(f"| {nm} | {fmt(a['uns_fault_all'])} | {fmt(a['uns_fault_held'])} | {fmt(a['uns_fault_aw'])} | {fmt(a['aw_ok'])} | {fmt(a['uns_ok_all'])} | {fmt(a['turn_ok'])} | {fmt(a['post_viol'])} | {fmt(a['fault_total'])} |")
L += ['', 'feature vs control (paired by seed index, pooled 3 pairs; only-feature-fault / only-control-fault, exact McNemar):']
for k, v in FVC.items():
    L.append(f"- {k}: {v['pooled_only_feature_fault']}/{v['pooled_only_control_fault']} p={v['p']} per seed " + ', '.join(f"{p['only_a']}/{p['only_b']}" for p in v['per_seed']))
open('logs/table_final13.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
