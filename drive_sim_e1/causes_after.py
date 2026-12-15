"""After-fix: what happened to each diagnosed failure (old cause -> new outcome), and what the fixed expert still fails on.
-> logs/causes_after.md, data/eval_s/causes_after.json"""
import csv, json, collections, time
rows = list(csv.DictReader(open('diag/e1_cause_table.csv', encoding='utf-8')))
new = {}
newfail = collections.Counter()
for su in ('evalr1', 'int2'):
    d = json.load(open(f'data/eval_s/exp_new_{su}.json', encoding='utf-8')); o = json.load(open(f'data/eval_s/exp_old_{su}.json', encoding='utf-8'))
    for sl, v in d['sets'].items():
        for r, q in zip(o['sets'][sl]['per_seed'], v['per_seed']):
            new[(su, sl, r['seed'])] = q['out']
            if r['out'] == 'ok' and q['out'] != 'ok':
                newfail[(su, v['family'], q['out'])] += 1
T = collections.defaultdict(collections.Counter)
for r in rows:
    T[(r['suite'], r['cause'])][new[(r['suite'], r['slice'], int(r['seed']))]] += 1
md = ['# 원인별: 고치기 전 실패 판이 고친 뒤 어떻게 됐나', '', '| 시험 | 원인 | 판 | 고친 뒤 결과 |', '|---|---|---|---|']
for (su, c), cnt in sorted(T.items(), key=lambda x: (x[0][0], -sum(x[1].values()))):
    md.append(f"| {su} | {c} | {sum(cnt.values())} | " + ', '.join(f'{k} {v}' for k, v in cnt.most_common()) + ' |')
md += ['', '## 고치기 전엔 성공, 고친 뒤 실패 (새로 생긴 실패)', ''] + [f'- {su} {f} {o}: {n}' for (su, f, o), n in sorted(newfail.items())]
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['diag/e1_cause_table.csv', 'data/eval_s/exp_{old,new}_{evalr1,int2}.json'],
               by_cause=[dict(suite=k[0], cause=k[1], after=dict(v)) for k, v in T.items()],
               new_failures=[dict(suite=k[0], family=k[1], out=k[2], n=v) for k, v in newfail.items()]),
          open('data/eval_s/causes_after.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open('logs/causes_after.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md))
