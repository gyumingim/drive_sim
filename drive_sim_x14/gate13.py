"""cyc13 gate (decisions.md 23:25, rule 5): python gate13.py NAME [REF=s10]  -> prints + data/eval_s/gate13_NAME.json
reads data/eval_s/{NAME,REF}_gate.json and {NAME,REF}_gen11.json (unseen = yjunc + five)."""
import json, sys, time
from math import comb
E = 'data/eval_s/'
SL = ['rot', 'uns', 'uns_aw', 'obs', 'clo', 'aly', 'sch']


def mcn(x, y):
    n = x + y
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def gen_ok(r):
    m = r['m']
    return m.get('completed', 0) >= 1 and not m.get('coll_fault', 0) and not m.get('coll_unavoid', 0) and not m.get('red', 0) and not m.get('off_route', 0)


def judge(n, ref='s10'):
    A = json.load(open(f'{E}{n}_gate.json', encoding='utf-8'))['sets']; R = json.load(open(f'{E}{ref}_gate.json', encoding='utf-8'))['sets']
    res = dict(name=n, ref=ref, created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=[f'{E}{n}_gate.json', f'{E}{ref}_gate.json', f'{E}{n}_gen11.json', f'{E}{ref}_gen11.json'])
    fa = {}; x = y = 0
    for sl in SL:
        a = {r['seed']: r for r in A[sl]['per_seed']}; b = {r['seed']: r for r in R[sl]['per_seed']}
        assert set(a) == set(b), sl
        for s in a:
            fn, fr = a[s]['out'] == 'fault', b[s]['out'] == 'fault'
            x += fr and not fn; y += fn and not fr
        fa[sl] = dict(ok=A[sl]['summary']['ok'], ref_ok=R[sl]['summary']['ok'], n=A[sl]['summary']['n'], fault=A[sl]['summary']['fault'], ref_fault=R[sl]['summary']['fault'])
    tot_f = sum(v['fault'] for v in fa.values()); tot_r = sum(v['ref_fault'] for v in fa.values())
    p = mcn(x, y)
    a1 = tot_f < tot_r and p < 0.1
    c, cr = A['clo']['summary'], R['clo']['summary']
    a2 = c['postturn_viol'] <= cr['postturn_viol'] + 2
    a3 = c['turnaround_ok'] >= cr['turnaround_ok'] - 3
    a4 = {sl: (v['ok'] / v['n'] * 100 >= v['ref_ok'] / v['n'] * 100 - 3) for sl, v in fa.items()}
    try:
        G = json.load(open(f'{E}{n}_gen11.json', encoding='utf-8'))['sets']; GR = json.load(open(f'{E}{ref}_gen11.json', encoding='utf-8'))['sets']
        gx = gy = 0; go = gro = 0
        for st in ('yjunc', 'five'):
            a = {r['seed']: gen_ok(r) for r in G[st]['per_seed']}; b = {r['seed']: gen_ok(r) for r in GR[st]['per_seed']}
            for s in a:
                go += a[s]; gro += b[s]; gx += a[s] and not b[s]; gy += b[s] and not a[s]
        gp = mcn(gx, gy); a5 = not (go < gro and gp < 0.1)
        res['unseen'] = dict(ok=go, ref_ok=gro, only_new=gx, only_ref=gy, p=round(gp, 4))
    except FileNotFoundError:
        a5 = None; res['unseen'] = 'missing'
    res.update(fam=fa, pooled_fault=dict(new=tot_f, ref=tot_r, only_ref_fault=x, only_new_fault=y, p=round(p, 4)),
               postturn_viol=[cr['postturn_viol'], c['postturn_viol']], turnaround_ok=[cr['turnaround_ok'], c['turnaround_ok']],
               A1=a1, A2=a2, A3=a3, A4=all(a4.values()), A4_by=a4, A5=a5, gate_sum=sum(v['ok'] for v in fa.values()),
               PASS=bool(a1 and a2 and a3 and all(a4.values()) and a5))
    return res


if __name__ == '__main__':
    r = judge(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 's10')
    json.dump(r, open(f'{E}gate13_{sys.argv[1]}.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    for sl, v in r['fam'].items():
        print(f"{sl}: {v['ref_ok']}->{v['ok']} /{v['n']} fault {v['ref_fault']}->{v['fault']} {'' if r['A4_by'][sl] else 'FAIL'}")
    pf = r['pooled_fault']
    print(f"A1 pooled at-fault {pf['ref']}->{pf['new']} (only ref {pf['only_ref_fault']}, only new {pf['only_new_fault']}, p={pf['p']}) {'' if r['A1'] else 'FAIL'}")
    print(f"A2 post-turn viol {r['postturn_viol']} {'' if r['A2'] else 'FAIL'} | A3 turnaround ok {r['turnaround_ok']} {'' if r['A3'] else 'FAIL'} | A5 unseen {r['unseen']} {'' if r['A5'] else 'FAIL'}")
    print('GATE13', 'PASS' if r['PASS'] else 'FAIL', 'sum', r['gate_sum'])
