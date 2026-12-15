"""cyc13 gate table: python gate_table13.py -> logs/gate_table13.md + data/eval_s/gate_table13.json"""
import json, time
E = 'data/eval_s/'; N = [f'c13{a}_s{s}' for a in 'cf' for s in range(3)]
G = {n: json.load(open(f'{E}gate13_{n}.json', encoding='utf-8')) for n in N}
r0 = G[N[0]]['fam']
L = ['# cyc13 gate (fresh seeds 9,600,000–; ref = s10 re-run on the same seeds)', '',
     '| model | PASS | rot | uns /300 | all-way /100 | obs | clo /200 | aly | sch | turnaround /94 | post-turn viol | pooled at-fault (only s10/only m, p) | unseen Y/5 /100 | sum |', '|' + '---|' * 14]
L.append('| s10 (ref) | — | ' + ' | '.join(f"{r0[s]['ref_ok']} ({r0[s]['ref_fault']})" for s in r0) + f" | {G[N[0]]['turnaround_ok'][0]} | {G[N[0]]['postturn_viol'][0]} | {G[N[0]]['pooled_fault']['ref']} | {G[N[0]]['unseen']['ref_ok']} | {sum(v['ref_ok'] for v in r0.values())} |")
for n, g in G.items():
    pf = g['pooled_fault']; fails = [k for k in ('A1', 'A2', 'A3', 'A4', 'A5') if not g[k]]
    L.append(f"| {n} | {'PASS' if g['PASS'] else 'FAIL ' + ','.join(fails)} | " + ' | '.join(f"{v['ok']} ({v['fault']})" for v in g['fam'].values()) +
             f" | {g['turnaround_ok'][1]} | {g['postturn_viol'][1]} | {pf['new']} ({pf['only_ref_fault']}/{pf['only_new_fault']}, p={pf['p']}) | {g['unseen']['ok']} | {g['gate_sum']} |")
open('logs/gate_table13.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=[f'{E}gate13_{n}.json' for n in N], gates=G), open(f'{E}gate_table13.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('\n'.join(L))
