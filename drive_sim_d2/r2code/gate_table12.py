"""cyc12 gate summary: python gate_table12.py -> data/eval_s/gate_table12.json + logs/gate_table12.md (dev sums, uns/clo details, verdicts)"""
import json, time, re
E = 'data/eval_s/'; names = ['s10_ref12'] + [f'c12{a}_s{s}' for a in 'cd' for s in range(3)]
L = lambda f: json.load(open(E + f + '.json', encoding='utf-8'))['sets']
T = {}
for n in names:
    A, X = L(n), L(n + '_ext')
    ok = lambda rs: sum(r['out'] == 'ok' for r in rs)
    fam = {f: A[f'scen_{f}_test']['per_seed'] for f in ('rot', 'obs', 'aly', 'sch')}
    uns = A['scen_uns_test']['per_seed'] + A['scen_uns']['per_seed']; clo = A['scen_clo_test']['per_seed'] + X['scen_clo_test']['per_seed']
    ta = [r for r in clo if (r['det'] or {}).get('kind') == 'turnaround']
    row = {f: ok(v) for f, v in fam.items()}
    row.update(uns=ok(uns), uns_fault=sum(r['out'] == 'fault' for r in uns), clo=ok(clo), clo_fault=sum(r['out'] == 'fault' for r in clo),
               turn_ok=ok(ta), turn_n=len(ta), post_viol=sum(r['out'] == 'red' for r in ta))
    row['dev_sum'] = sum(row[f] for f in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch'))
    if n != 's10_ref12':
        g = open(f'logs/gate_c12_{n}.txt', encoding='utf-8').read(); row['verdict'] = re.search(r'GATE12 (\w+)', g).group(1)
        row['fails'] = [l.split(':')[0] for l in g.split('\n') if l.endswith('FAIL') and 'missing' not in l and not l.startswith(('GATE', 'SCEN'))]
    T[n] = row
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=[E + n + s + '.json' for n in names for s in ('', '_ext')], rule='gate_c12.py (gate3 target uns + G1-G3) vs s10_ref12', table=T),
          open(E + 'gate_table12.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
H = '| 모델 | 판정 | 회전 /50 | 무신호 /100 (과실) | 장애물 /50 | 막다른 길 /200 (과실) | 전환 성공 | 전환 뒤 위반 | 골목 | 어린이 | dev 합 | 걸린 조건 |'
M = [H, '|' + '---|' * 12]
for n, r in T.items():
    M.append(f"| {n} | {r.get('verdict', '기준')} | {r['rot']} | {r['uns']} ({r['uns_fault']}) | {r['obs']} | {r['clo']} ({r['clo_fault']}) | {r['turn_ok']}/{r['turn_n']} | {r['post_viol']} | {r['aly']} | {r['sch']} | {r['dev_sum']} | {', '.join(r.get('fails', []))} |")
open('logs/gate_table12.md', 'w', encoding='utf-8').write('\n'.join(M) + '\n'); print('\n'.join(M))
