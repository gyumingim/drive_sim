"""EVAL-R2 table: fixed expert vs r2 (3 seeds: mean [min-max]). -> logs/table_evalr2.md, data/eval_s/table_evalr2.json"""
import json, time
import numpy as np

FAMS = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
KO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5갈래')
L = lambda n: json.load(open(f'data/eval_s/{n}_evalr2.json', encoding='utf-8'))
E = L('expert'); S = {k: L(f'r2_s{k}') for k in (3, 4, 5)}
assert len({d['set_sha256'] for d in [E] + list(S.values())}) == 1
rows = []; md = [f'# EVAL-R2 (고친 시뮬, {E["total"]["total_n"]} 판, sha256 {E["set_sha256"][:16]}…) — {time.strftime("%Y-%m-%d %H:%M")}', '',
                 '| 계열 | 판 | 선생님 성공 % (과실/시간초과) | r2 평균 성공 % [범위] | r2 과실 평균 [범위] | r2 시간초과 평균 [범위] |', '|---|---|---|---|---|---|']


def mr(v, d=1):
    return f'{np.mean(v):.{d}f} [{min(v):.{d}f}–{max(v):.{d}f}]'


for f in FAMS:
    e = E['families'][f]; ss = [S[k]['families'][f] for k in S]
    r = dict(family=f, n=e['n'], expert=dict(success=e['success'], fault=e['fault'], timeout=e['timeout'], unavoid=e['unavoid']),
             r2=dict(success=[s['success'] for s in ss], fault=[s['fault'] for s in ss], timeout=[s['timeout'] for s in ss], unavoid=[s['unavoid'] for s in ss]))
    rows.append(r)
    md.append(f"| {KO[f]} | {e['n']} | {100 * e['success']:.1f} ({e['fault']}/{e['timeout']}) | {mr([100 * x for x in r['r2']['success']])} | "
              f"{mr(r['r2']['fault'], 1)} | {mr(r['r2']['timeout'], 1)} |")
st = [S[k]['total'] for k in S]
md.append(f"| 요약 점수 | | {100 * E['total']['summary_score']:.1f} | {mr([100 * t['summary_score'] for t in st])} | | |")
md.append(f"| 전체 과실률 % | | {100 * E['total']['total_fault_rate']:.2f} | {mr([100 * t['total_fault_rate'] for t in st], 2)} | | |")
uE = E['families']['uns']; md += ['', '무신호 안 (성공/판, 과실):']
for k in ('allway', 'minor_stop', 'unprot_left', 'priority'):
    b = uE.get('by_' + k)
    if b:
        md.append(f"- {k}: 선생님 {b['ok']}/{b['n']} ({b['fault']}) · r2 " + ' / '.join(f"{S[s]['families']['uns']['by_' + k]['ok']} ({S[s]['families']['uns']['by_' + k]['fault']})" for s in S))
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['data/eval_s/expert_evalr2.json'] + [f'data/eval_s/r2_s{k}_evalr2.json' for k in S],
               set_sha256=E['set_sha256'], rows=rows, totals=dict(expert=E['total'], r2=st)), open('data/eval_s/table_evalr2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open('logs/table_evalr2.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md))
