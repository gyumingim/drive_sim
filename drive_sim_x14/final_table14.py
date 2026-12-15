"""cyc14 final table: python final_table14.py -> data/eval_s/table_final14.json + logs/table_final14.md
Reads data/eval_s/<m>_final.json (seeds 960000–: uns 500 held + 100 all-way 961000–, other families 200). Paired exact McNemar on at-fault."""
import json, time, os
from math import comb
import numpy as np
E = 'data/eval_s/'
SL = ['rot', 'uns', 'uns_aw', 'obs', 'clo', 'aly', 'sch']
ARMS = {'R': ['c14r_s0'], 'B': [f'c14b_s{s}' for s in range(3)], 'F': [f'c14f_s{s}' for s in range(3)], 'G': [f'c14g_s{s}' for s in range(3)]}
MODELS = ['s10', 'expert', 's9'] + [m for v in ARMS.values() for m in v]


def mcn(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def pair(Ra, Rb, sls):
    x = y = 0
    for sl in sls:
        assert set(Ra[sl]) == set(Rb[sl])
        for s in Ra[sl]:
            fa, fb = Ra[sl][s]['out'] == 'fault', Rb[sl][s]['out'] == 'fault'; x += fa and not fb; y += fb and not fa
    return dict(only_a=x, only_b=y, p=round(mcn(x, y), 4))


T = {}; RR = {}; inputs = {}
for m in MODELS:
    if not os.path.exists(f'{E}{m}_final.json'):
        continue
    d = json.load(open(f'{E}{m}_final.json', encoding='utf-8')); R = {sl: {r['seed']: r for r in d['sets'][sl]['per_seed']} for sl in SL}
    RR[m] = R; inputs[m] = dict(ckpt=d['ckpt'], created=d['created'], flags=d['flags'])
    row = {sl: dict(n=len(R[sl]), ok=sum(r['out'] == 'ok' for r in R[sl].values()), fault=sum(r['out'] == 'fault' for r in R[sl].values())) for sl in SL}
    c = d['sets']['clo']['summary']
    row['turn'] = dict(ok=c['turnaround_ok'], n=c['turnaround_n'], post_viol=c['postturn_viol'], post_car_fault=c['postturn_car_fault'])
    row['uns_fault_all'] = row['uns']['fault'] + row['uns_aw']['fault']; row['fault_total'] = sum(row[sl]['fault'] for sl in SL)
    if 's10' in RR and m != 's10':
        row['vs_s10'] = {k: pair(R, RR['s10'], s) for k, s in (('all', SL), ('uns_all', ['uns', 'uns_aw']), ('uns_aw', ['uns_aw']))}
    T[m] = row
A = {}
for arm, ms in ARMS.items():
    ms = [m for m in ms if m in T]
    if not ms:
        continue
    def st(f):
        v = [f(T[m]) for m in ms]; return dict(mean=round(float(np.mean(v)), 1), lo=min(v), hi=max(v), vals=v)
    a = dict(models=ms, post_viol=st(lambda r: r['turn']['post_viol']), turn_ok=st(lambda r: r['turn']['ok']), uns_fault_all=st(lambda r: r['uns_fault_all']),
             uns_fault_held=st(lambda r: r['uns']['fault']), aw_fault=st(lambda r: r['uns_aw']['fault']), fault_total=st(lambda r: r['fault_total']),
             **{f'{sl}_ok': st(lambda r, sl=sl: r[sl]['ok']) for sl in SL})
    if 's10' in RR:   # pooled vs s10 (s10 rows reused per checkpoint -> optimistic p, 추정)
        for k, s in (('all', SL), ('uns_all', ['uns', 'uns_aw']), ('uns_aw', ['uns_aw'])):
            x = sum(T[m]['vs_s10'][k]['only_a'] for m in ms); y = sum(T[m]['vs_s10'][k]['only_b'] for m in ms)
            a[f'vs_s10_{k}'] = dict(only_arm=x, only_s10=y, p=round(mcn(x, y), 4))
    A[arm] = a
CMP = {}
for arm in ('F', 'G'):
    per = []; pooled = {}
    for s in range(3):
        a, b = f'c14{arm.lower()}_s{s}', f'c14b_s{s}'
        if a in RR and b in RR:
            per.append(dict(seed=s, post_viol=[T[a]['turn']['post_viol'], T[b]['turn']['post_viol']], turn_ok=[T[a]['turn']['ok'], T[b]['turn']['ok']],
                            **{k: pair(RR[a], RR[b], sl) for k, sl in (('all', SL), ('uns_all', ['uns', 'uns_aw']), ('uns_aw', ['uns_aw']))}))
    for k in ('all', 'uns_all', 'uns_aw'):
        x = sum(p[k]['only_a'] for p in per); y = sum(p[k]['only_b'] for p in per); pooled[k] = dict(only_arm=x, only_B=y, p=round(mcn(x, y), 4))
    CMP[f'{arm}_vs_B'] = dict(per_seed=per, pooled=pooled, fewer_viol_all_seeds=bool(per) and all(p['post_viol'][0] < p['post_viol'][1] for p in per), n_pairs=len(per))
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=inputs, table=T, arms=A, vs_B=CMP)
json.dump(out, open(f'{E}table_final14.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
L = ['# cyc14 final (seeds 960000–: uns 500 held + all-way 100 (961000–); other families 200). ok (at-fault)', f'created {out["created"]}', '',
     '| model | ' + ' | '.join(SL) + ' | turnaround | post-turn viol | uns at-fault /600 | at-fault total | vs s10 at-fault (only m / only s10, p) |', '|' + '---|' * 13]
for m, r in T.items():
    v = r.get('vs_s10', {}).get('all'); vs = f"{v['only_a']}/{v['only_b']} p={v['p']}" if v else ''
    L.append(f"| {m} | " + ' | '.join(f"{r[sl]['ok']} ({r[sl]['fault']})" for sl in SL) + f" | {r['turn']['ok']}/{r['turn']['n']} | {r['turn']['post_viol']} | {r['uns_fault_all']} | {r['fault_total']} | {vs} |")
fmt = lambda d: f"{d['mean']} [{d['lo']}–{d['hi']}]"
L += ['', '| arm | n | post-turn viol | turnaround ok | uns at-fault /600 | all-way at-fault /100 | at-fault total | vs s10 pooled uns_all / uns_aw / all (only arm / only s10, p) |', '|---|---|---|---|---|---|---|---|']
for arm, a in A.items():
    vv = ' ; '.join(f"{a[f'vs_s10_{k}']['only_arm']}/{a[f'vs_s10_{k}']['only_s10']} p={a[f'vs_s10_{k}']['p']}" for k in ('uns_all', 'uns_aw', 'all')) if 'vs_s10_all' in a else ''
    L.append(f"| {arm} | {len(a['models'])} | {fmt(a['post_viol'])} | {fmt(a['turn_ok'])} | {fmt(a['uns_fault_all'])} | {fmt(a['aw_fault'])} | {fmt(a['fault_total'])} | {vv} |")
L += ['', 'F/G vs B (paired by training seed; post-turn viol arm vs B; at-fault only-arm / only-B, exact McNemar):']
for k, v in CMP.items():
    L.append(f"- {k}: viol per seed " + ', '.join(f"s{p['seed']} {p['post_viol'][0]} vs {p['post_viol'][1]}" for p in v['per_seed']) + f"; fewer in all seeds: {v['fewer_viol_all_seeds']} ({v['n_pairs']} pairs); pooled at-fault " +
             ', '.join(f"{kk} {pp['only_arm']}/{pp['only_B']} p={pp['p']}" for kk, pp in v['pooled'].items()))
open('logs/table_final14.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
