"""cyc14 gate (decisions.md 02:00, rule 5): python gate14.py -> data/eval_s/gate14.json + logs/gate_table14.md
Candidates = F and G checkpoints with data/eval_s/<name>_gate.json; reference s10_gate.json (same seeds). A1-A3 per checkpoint, A4 arm-level pooled."""
import json, os, time
from math import comb
E = 'data/eval_s/'
SL = ['rot', 'uns', 'uns_aw', 'obs', 'clo', 'aly', 'sch']
CANDS = {'F': ['c14f_s0', 'c14f_s1', 'c14f_s2'], 'G': ['c14g_s0', 'c14g_s1', 'c14g_s2']}


def mcn(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def load(n):
    d = json.load(open(f'{E}{n}_gate.json', encoding='utf-8'))
    return d, {sl: {r['seed']: r for r in d['sets'][sl]['per_seed']} for sl in SL}


dR, R = load('s10')
def disc(A, sls):
    x = y = 0
    for sl in sls:
        assert set(A[sl]) == set(R[sl]), sl
        for s in A[sl]:
            fa, fr = A[sl][s]['out'] == 'fault', R[sl][s]['out'] == 'fault'
            x += fa and not fr; y += fr and not fa
    return x, y   # only candidate fault, only s10 fault


def nf(A, sls):
    return sum(A[sl][s]['out'] == 'fault' for sl in sls for s in A[sl])


res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ref='s10', inputs={'s10': dict(file=f'{E}s10_gate.json', created=dR['created'])}, ckpt={}, arm={})
cr = dR['sets']['clo']['summary']
for arm, names in CANDS.items():
    have = [n for n in names if os.path.exists(f'{E}{n}_gate.json')]
    if not have:
        continue
    L = {n: load(n) for n in have}
    a4 = {}
    for key, sls in (('allway', ['uns_aw']), ('uns_all', ['uns', 'uns_aw'])):
        x = y = 0; tot = ref = 0
        for n in have:
            xx, yy = disc(L[n][1], sls); x += xx; y += yy; tot += nf(L[n][1], sls); ref += nf(R, sls)
        a4[key] = dict(pooled_fault=tot, pooled_ref_fault=ref, only_cand=x, only_s10=y, p=round(mcn(x, y), 4), lower_sig=bool(tot < ref and mcn(x, y) < 0.1))
    res['arm'][arm] = dict(models=have, A4=a4)
    for n in have:
        d, A = L[n]; c = d['sets']['clo']['summary']
        res['inputs'][n] = dict(file=f'{E}{n}_gate.json', created=d['created'], ckpt=d['ckpt'])
        fam = {sl: dict(ok=d['sets'][sl]['summary']['ok'], n=d['sets'][sl]['summary']['n'], fault=d['sets'][sl]['summary']['fault'],
                        ref_ok=dR['sets'][sl]['summary']['ok'], ref_fault=dR['sets'][sl]['summary']['fault']) for sl in SL}
        a1 = c['postturn_viol'] <= cr['postturn_viol'] + 2
        a2 = c['turnaround_ok'] >= cr['turnaround_ok'] - 3
        a3_by = {sl: v['ok'] / v['n'] * 100 >= v['ref_ok'] / v['n'] * 100 - 3 for sl, v in fam.items()}
        own = {'allway': nf(A, ['uns_aw']) <= nf(R, ['uns_aw']), 'uns_all': nf(A, ['uns', 'uns_aw']) <= nf(R, ['uns', 'uns_aw'])}
        a4 = any(a4v['lower_sig'] and own[k] for k, a4v in res['arm'][arm]['A4'].items())
        x, y = disc(A, SL)
        res['ckpt'][n] = dict(arm=arm, fam=fam, postturn_viol=[cr['postturn_viol'], c['postturn_viol']], turnaround_ok=[cr['turnaround_ok'], c['turnaround_ok']],
                              postturn_car_fault=[cr['postturn_car_fault'], c['postturn_car_fault']],
                              A1=a1, A2=a2, A3=all(a3_by.values()), A3_by=a3_by, A4=a4, A4_own_not_worse=own,
                              fault_total=[nf(R, SL), nf(A, SL)], fault_vs_s10=dict(only_cand=x, only_s10=y, p=round(mcn(x, y), 4)),
                              gate_sum=sum(v['ok'] for v in fam.values()), PASS=bool(a1 and a2 and all(a3_by.values()) and a4))
P = [n for n, v in res['ckpt'].items() if v['PASS']]
res['passing'] = P
res['adopt'] = sorted(P, key=lambda n: (-res['ckpt'][n]['gate_sum'], res['ckpt'][n]['fault_total'][1]))[0] if P else None
json.dump(res, open(f'{E}gate14.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
T = ['# cyc14 gate (seeds 9,700,000– uns held 300 + 9,710,000– all-way 100; 9,720,000– rot/obs/aly/sch 100, clo 200). ok (at-fault)', f'created {res["created"]}', '',
     '| model | ' + ' | '.join(SL) + ' | turnaround | post-turn viol | at-fault total | A1 viol | A2 turn | A3 fam | A4 fault | PASS | gate sum |', '|' + '---|' * 17]
T.append('| s10 | ' + ' | '.join(f"{dR['sets'][sl]['summary']['ok']} ({dR['sets'][sl]['summary']['fault']})" for sl in SL) + f" | {cr['turnaround_ok']}/{cr['turnaround_n']} | {cr['postturn_viol']} | {nf(R, SL)} | | | | | ref | {sum(dR['sets'][sl]['summary']['ok'] for sl in SL)} |")
yn = lambda b: 'ok' if b else 'FAIL'
for n, v in res['ckpt'].items():
    T.append(f"| {n} | " + ' | '.join(f"{v['fam'][sl]['ok']} ({v['fam'][sl]['fault']})" for sl in SL) + f" | {v['turnaround_ok'][1]} | {v['postturn_viol'][1]} | {v['fault_total'][1]} | {yn(v['A1'])} | {yn(v['A2'])} | {yn(v['A3'])} | {yn(v['A4'])} | {'PASS' if v['PASS'] else 'fail'} | {v['gate_sum']} |")
T += ['', 'A4 arm-level (pooled over the arm checkpoints vs s10 on the same seeds; only-cand / only-s10 at-fault, exact McNemar):']
for arm, a in res['arm'].items():
    for k, v in a['A4'].items():
        T.append(f"- {arm} {k}: {v['pooled_ref_fault']} -> {v['pooled_fault']} (s10 rows x{len(a['models'])}), {v['only_cand']}/{v['only_s10']} p={v['p']} {'LOWER (p<0.1)' if v['lower_sig'] else ''}")
T += ['', f"passing: {P or 'none'} -> adopt: {res['adopt'] or 'none (s10 stays)'}"]
open('logs/gate_table14.md', 'w', encoding='utf-8').write('\n'.join(T) + '\n'); print('\n'.join(T))
