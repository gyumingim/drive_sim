"""cyc13: each arm (3 ckpts pooled) vs s10 on FINAL, paired exact McNemar on at-fault per slice group. -> diag/c13_vs_s10.json"""
import json, time
from math import comb
E = 'data/eval_s/'
def mcn(x, y):
    n = x + y; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
L = lambda m: json.load(open(f'{E}{m}_final.json', encoding='utf-8'))['sets']
S = L('s10'); out = {}
for arm in 'cf':
    for grp, sls in (('uns_aw', ['uns_aw']), ('uns_held', ['uns']), ('uns_all', ['uns', 'uns_aw']), ('all', list(S))):
        x = y = 0
        for s in range(3):
            A = L(f'c13{arm}_s{s}')
            for sl in sls:
                a = {r['seed']: r['out'] == 'fault' for r in A[sl]['per_seed']}; b = {r['seed']: r['out'] == 'fault' for r in S[sl]['per_seed']}
                x += sum(b[k] and not a[k] for k in a); y += sum(a[k] and not b[k] for k in a)
        out[f'{arm}:{grp}'] = dict(only_s10_fault=x, only_arm_fault=y, p=round(mcn(x, y), 4))
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs='data/eval_s/{s10,c13c_s*,c13f_s*}_final.json', res=out), open('diag/c13_vs_s10.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
