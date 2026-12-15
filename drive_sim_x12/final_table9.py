"""cyc9 final table: python final_table9.py TAG name1,name2,...  -> data/eval_s/table_<TAG>.json + markdown on stdout.
Per model on data/eval_s/<name>_<TAG>.json: success per family, at-fault (incl. static contacts), clo turnaround ok/n, barrier/curb contacts,
post-turn stop violations (red among turnaround episodes), at-fault total over all families."""
import json, sys, time
FAM = ['rot', 'uns', 'obs', 'clo', 'aly', 'sch']
tag, names = sys.argv[1], sys.argv[2].split(',')
T = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), tag=tag, inputs=[f'data/eval_s/{n}_{tag}.json' for n in names], models={})
print('| 모델 | ' + ' | '.join(FAM) + ' | 방향 전환 성공 | 방호벽·연석 접촉 | 전환 뒤 일시정지 위반 | 과실 합 (6 계열) |')
print('|---' * (len(FAM) + 5) + '|')
for n in names:
    S = json.load(open(f'data/eval_s/{n}_{tag}.json', encoding='utf-8'))['sets']; row = {}
    for f in FAM:
        rs = S[f'scen_{f}_test']['per_seed']; row[f] = dict(ok=sum(r['out'] == 'ok' for r in rs), fault=sum(r['out'] == 'fault' for r in rs), n=len(rs))
    rs = S['scen_clo_test']['per_seed']; ta = [r for r in rs if (r['det'] or {}).get('kind') == 'turnaround']
    row['turn_ok'] = sum(r['out'] == 'ok' for r in ta); row['turn_n'] = len(ta)
    row['contact'] = sum(r['m'].get('collision_obj', 0) > 0 for r in rs); row['post_red'] = sum(r['out'] == 'red' for r in ta)
    row['fault_total'] = sum(row[f]['fault'] for f in FAM)
    T['models'][n] = row
    print(f"| {n} | " + ' | '.join(f"{row[f]['ok']} ({row[f]['fault']})" for f in FAM) + f" | {row['turn_ok']}/{row['turn_n']} | {row['contact']} | {row['post_red']} | {row['fault_total']} |")
json.dump(T, open(f'data/eval_s/table_{tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
