"""cyc14 generalisation table: python gen_table13.py -> logs/table_gen14.md + data/eval_s/table_gen14.json (seen tee/skew/double, unseen yjunc/five)"""
import json, time
from gate13 import gen_ok
import os
E = 'data/eval_s/'; M = [m for m in ['s10', 'c14r_s0'] + [f'c14{a}_s{s}' for a in 'bfg' for s in range(3)] if os.path.exists(f'{E}{m}_gen11.json')]
T = {}
for m in M:
    d = json.load(open(f'{E}{m}_gen11.json', encoding='utf-8'))
    row = {}
    for nm, sts in (('seen', ('tee', 'skew', 'double')), ('unseen', ('yjunc', 'five'))):
        rr = [r for st in sts for r in d['sets'][st]['per_seed']]
        row[nm] = dict(n=len(rr), ok=sum(gen_ok(r) for r in rr), fault=sum(r['m'].get('coll_fault', 0) > 0 for r in rr))
    row['created'] = d.get('created'); row['flags'] = d.get('flags'); T[m] = row
L = ['| model | seen tee/skew/double /150 (at-fault) | unseen Y/5-way /100 (at-fault) |', '|---|---|---|']
L += [f"| {m} | {r['seen']['ok']} ({r['seen']['fault']}) | {r['unseen']['ok']} ({r['unseen']['fault']}) |" for m, r in T.items()]
open('logs/table_gen14.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=[f'{E}{m}_gen11.json' for m in M], table=T), open(f'{E}table_gen14.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('\n'.join(L))
