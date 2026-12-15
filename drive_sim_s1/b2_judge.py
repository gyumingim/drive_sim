"""BASE2 judge (decisions.md M6, fixed before results): BASE2 3-seed mean on EVAL-R2 must have summary_score >= r2 3-seed mean AND
total_fault <= r2 mean. Also the table BASE (round 1) vs BASE2 vs r2. -> data/eval_s/decision_b2.json, logs/table_b2.md"""
import json, os, time
import numpy as np
from d1run import mcnemar

R2 = ['r2_s3', 'r2_s4', 'r2_s5']; B1 = ['d1_base_s10', 'd1_base_s11', 'd1_base_s12']; B2 = ['d1_b2_s31', 'd1_b2_s32', 'd1_b2_s33']
FAMS = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
KO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5')
E = {n: json.load(open(f'data/eval_s/{n}_evalr2.json', encoding='utf-8')) for n in R2 + B1 + B2 if os.path.exists(f'data/eval_s/{n}_evalr2.json')}
shas = {e['set_sha256'] for e in E.values()}
assert len(shas) == 1 and list(shas)[0].startswith('26f57749'), shas
have = lambda g: [n for n in g if n in E]


def outs(n):
    return {(sl, r['seed']): r['out'] for sl, d in E[n]['sets'].items() for r in d['per_seed']}


def paired(A, B):   # pooled over seed pairs (i-th with i-th): fault in A only vs B only
    a = b = 0
    for x, y in zip(A, B):
        oa, ob = outs(x), outs(y)
        for k in oa:
            fa, fb = oa[k] == 'fault', ob[k] == 'fault'
            a += fa and not fb; b += fb and not fa
    return a, b, mcnemar(a, b)


def row(g):
    ns = have(g)
    return dict(names=ns, summary=[E[n]['total']['summary_score'] for n in ns], fault=[E[n]['total']['total_fault'] for n in ns],
                timeout=[E[n]['total']['total_timeout'] for n in ns], fam={f: [E[n]['families'][f]['success'] for n in ns] for f in FAMS})


T = {k: row(g) for k, g in (('r2', R2), ('base', B1), ('base2', B2))}
dec = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), rule='M6: mean summary(BASE2) >= mean summary(r2) and mean total_fault(BASE2) <= mean total_fault(r2)',
           set_sha256=list(shas)[0], inputs={n: f'data/eval_s/{n}_evalr2.json' for n in E}, table=T)
if len(have(B2)) == 3:
    s2, s0 = float(np.mean(T['base2']['summary'])), float(np.mean(T['r2']['summary'])); f2, f0 = float(np.mean(T['base2']['fault'])), float(np.mean(T['r2']['fault']))
    dec.update(summary_base2=s2, summary_r2=s0, fault_base2=f2, fault_r2=f0, pass_summary=s2 >= s0, pass_fault=f2 <= f0, passed=bool(s2 >= s0 and f2 <= f0),
               paired_fault_base2_vs_r2=paired(B2, R2), paired_fault_base2_vs_base=paired(B2, B1))
else:
    dec['passed'] = None; dec['note'] = f'BASE2 incomplete: {have(B2)}'
json.dump(dec, open('data/eval_s/decision_b2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
f1 = lambda xs, p=1, m=100: f"{np.mean(xs) * m:.{p}f} [{min(xs) * m:.{p}f}–{max(xs) * m:.{p}f}]" if xs else '-'
L = [f'# BASE (DAgger 1 바퀴) vs BASE2 (+2 바퀴, 교란) vs r2 — EVAL-R2 set {list(shas)[0][:8]}, {dec["created"]}', '',
     '평균 [최소–최대], 3 시드씩. 성공률 %.', '', '| | r2 | BASE | BASE2 |', '|---|---|---|---|',
     '| 요약 점수 (8 가족 성공 평균) | ' + ' | '.join(f1(T[k]['summary']) for k in ('r2', 'base', 'base2')) + ' |',
     '| 과실 합 (5,400 판) | ' + ' | '.join(f1(T[k]['fault'], 0, 1) for k in ('r2', 'base', 'base2')) + ' |',
     '| 시간초과 합 | ' + ' | '.join(f1(T[k]['timeout'], 0, 1) for k in ('r2', 'base', 'base2')) + ' |']
for f in FAMS:
    L.append(f'| {KO[f]} 성공 | ' + ' | '.join(f1(T[k]['fam'][f]) for k in ('r2', 'base', 'base2')) + ' |')
if dec.get('passed') is not None:
    a, b, p = dec['paired_fault_base2_vs_r2']; a1, b1, p1 = dec['paired_fault_base2_vs_base']
    L += ['', f"과실 짝 비교 (McNemar, 시드 짝 합침): BASE2 만 과실 {a} / r2 만 과실 {b}, p={p:.3g}; BASE2 만 {a1} / BASE 만 {b1}, p={p1:.3g}",
          '', f"**규칙 M6: 요약 {dec['summary_base2']:.4f} vs r2 {dec['summary_r2']:.4f} ({'통과' if dec['pass_summary'] else '실패'}), "
              f"과실 {dec['fault_base2']:.1f} vs r2 {dec['fault_r2']:.1f} ({'통과' if dec['pass_fault'] else '실패'}) → {'BASE2 통과' if dec['passed'] else 'BASE2 실패'}**"]
open('logs/table_b2.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
