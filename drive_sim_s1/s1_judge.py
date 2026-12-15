"""s1 judge (decisions.md section 8, fixed before results). Reads EVAL-R2 jsons: r2 + BASE2 from drive_sim_d1/data/eval_s (read only), S1 from data/eval_s.
-> data/eval_s/decision_s1.json, logs/table_s1.md; if adopted copies the median seed (by total faults) to data/student_s1.pt."""
import json, os, shutil, time
import numpy as np
from math import comb

D1 = os.path.join('..', 'drive_sim_d1', 'data', 'eval_s')
R2 = ['r2_s3', 'r2_s4', 'r2_s5']; B2 = ['d1_b2_s31', 'd1_b2_s32', 'd1_b2_s33']; S1 = ['s1_s31', 's1_s32', 's1_s33']
FAMS = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
KO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5')


def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def path(n):
    return os.path.join('data', 'eval_s', f'{n}_evalr2.json') if n.startswith('s1_') else os.path.join(D1, f'{n}_evalr2.json')


E = {n: json.load(open(path(n), encoding='utf-8')) for n in R2 + B2 + S1 if os.path.exists(path(n))}
shas = {e['set_sha256'] for e in E.values()}
assert len(shas) == 1 and list(shas)[0].startswith('26f57749'), shas
have = lambda g: [n for n in g if n in E]


def outs(n, fam=None):
    return {(sl, r['seed']): r['out'] for sl, d in E[n]['sets'].items() if fam is None or d['family'] == fam for r in d['per_seed']}


def paired(A, B, fam=None):   # pooled over seed pairs: fault in A only vs fault in B only
    a = b = 0; per = []
    for x, y in zip(A, B):
        oa, ob = outs(x, fam), outs(y, fam); pa = pb = 0
        for k in oa:
            fa, fb = oa[k] == 'fault', ob[k] == 'fault'
            pa += fa and not fb; pb += fb and not fa
        a += pa; b += pb; per.append([x, y, pa, pb, mcnemar(pa, pb)])
    return dict(a_only=a, b_only=b, p=mcnemar(a, b), per_pair=per)


def row(g):
    ns = have(g)
    return dict(names=ns, summary=[E[n]['total']['summary_score'] for n in ns], fault=[E[n]['total']['total_fault'] for n in ns],
                timeout=[E[n]['total']['total_timeout'] for n in ns],
                fam={f: dict(success=[E[n]['families'][f]['success'] for n in ns], fault=[E[n]['families'][f]['fault'] for n in ns],
                             timeout=[E[n]['families'][f]['timeout'] for n in ns]) for f in FAMS},
                slices={sl: dict(fault=[E[n]['sets'][sl]['summary']['fault'] for n in ns], timeout=[E[n]['sets'][sl]['summary']['timeout'] for n in ns],
                                 ok=[E[n]['sets'][sl]['summary']['ok'] for n in ns]) for sl in ('new_yjunc', 'new_five')})


T = {k: row(g) for k, g in (('r2', R2), ('base2', B2), ('s1', S1))}
dec = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), set_sha256=list(shas)[0], inputs={n: path(n) for n in E},
           rule_effect='unseen faults: all 3 S1 seeds < their BASE2 pair, OR pooled paired McNemar p<0.05 with all per-seed directions lower',
           rule_adopt='mean summary(S1) >= mean summary(r2) AND mean total_fault(S1) <= mean total_fault(r2); official = median seed by total faults',
           table=T)
if len(have(S1)) == 3:
    us, ub = T['s1']['fam']['unseen']['fault'], T['base2']['fam']['unseen']['fault']
    pu = paired(S1, B2, 'unseen'); pt = paired(S1, B2); pr = paired(S1, R2); pru = paired(S1, R2, 'unseen')
    lower = [a < b for a, b in zip(us, ub)]
    effect = bool(all(lower) or (pu['p'] < 0.05 and all(lower)))
    s, s0 = float(np.mean(T['s1']['summary'])), float(np.mean(T['r2']['summary'])); f, f0 = float(np.mean(T['s1']['fault'])), float(np.mean(T['r2']['fault']))
    adopt = bool(s >= s0 and f <= f0)
    order = sorted(S1, key=lambda n: (E[n]['total']['total_fault'], -E[n]['total']['summary_score'])); med = order[1]
    dec.update(unseen_fault_s1=us, unseen_fault_base2=ub, unseen_mean_s1=float(np.mean(us)), unseen_mean_base2=float(np.mean(ub)), per_seed_lower=lower,
               paired_unseen_s1_vs_base2=pu, paired_total_s1_vs_base2=pt, paired_total_s1_vs_r2=pr, paired_unseen_s1_vs_r2=pru, effect=effect,
               summary_s1=s, summary_r2=s0, fault_s1=f, fault_r2=f0, pass_summary=s >= s0, pass_fault=f <= f0, adopted=adopt, median_seed=med)
    if adopt:
        shutil.copyfile(os.path.join('data', med.replace('s1_', 's1_') + '.pt'), os.path.join('data', 'student_s1.pt'))
        dec['official'] = dict(file='drive_sim_s1/data/student_s1.pt', from_ckpt=f'drive_sim_s1/data/{med}.pt', copied=time.strftime('%Y-%m-%d %H:%M:%S'))
else:
    dec['adopted'] = None; dec['note'] = f'S1 incomplete: {have(S1)}'
json.dump(dec, open('data/eval_s/decision_s1.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

m = lambda xs, p=1, k=100: f"{np.mean(xs) * k:.{p}f} [{min(xs) * k:.{p}f}–{max(xs) * k:.{p}f}]" if xs else '-'
G = ('r2', 'base2', 's1')
L = [f'# r2 vs BASE2 vs S1 (신호 Y·5갈래 지도 추가) — EVAL-R2 set {list(shas)[0][:8]}, {dec["created"]}', '',
     '평균 [최소–최대], 3 시드씩 (r2 = s3/s4/s5, BASE2 = 31/32/33, S1 = 31/32/33). 성공률 %, 과실·시간초과는 판 수.', '',
     '| | r2 | BASE2 | S1 |', '|---|---|---|---|',
     '| 요약 점수 (8 가족 성공 평균) | ' + ' | '.join(m(T[k]['summary']) for k in G) + ' |',
     '| 과실 합 (5,400 판) | ' + ' | '.join(m(T[k]['fault'], 1, 1) for k in G) + ' |',
     '| 시간초과 합 | ' + ' | '.join(m(T[k]['timeout'], 1, 1) for k in G) + ' |']
for f in FAMS:
    L.append(f'| {KO[f]} 성공 / 과실 / 시간초과 | ' + ' | '.join(
        f"{m(T[k]['fam'][f]['success'])} / {np.mean(T[k]['fam'][f]['fault']):.1f} / {np.mean(T[k]['fam'][f]['timeout']):.1f}" if T[k]['names'] else '-' for k in G) + ' |')
for sl, ko in (('new_yjunc', '└ 신호 Y (400 판)'), ('new_five', '└ 신호 5갈래 (400 판)')):
    L.append(f'| {ko} 과실 / 시간초과 | ' + ' | '.join(f"{np.mean(T[k]['slices'][sl]['fault']):.1f} / {np.mean(T[k]['slices'][sl]['timeout']):.1f}" if T[k]['names'] else '-' for k in G) + ' |')
if dec.get('adopted') is not None:
    pu, pt, pr = dec['paired_unseen_s1_vs_base2'], dec['paired_total_s1_vs_base2'], dec['paired_total_s1_vs_r2']
    L += ['', '## 처음 보는 Y·5 과실 (주 질문)', '', '| 시드 짝 | BASE2 | S1 | S1 만 과실 | BASE2 만 과실 | McNemar p |', '|---|---|---|---|---|---|']
    for (x, y, a, b, p), fb, fs in zip(pu['per_pair'], dec['unseen_fault_base2'], dec['unseen_fault_s1']):
        L.append(f'| {x} ↔ {y} | {fb} | {fs} | {a} | {b} | {p:.3g} |')
    L += [f"| 합침 | {sum(dec['unseen_fault_base2'])} | {sum(dec['unseen_fault_s1'])} | {pu['a_only']} | {pu['b_only']} | {pu['p']:.3g} |", '',
          f"**효과 판정: {'효과 있음' if dec['effect'] else '효과 확인 안 됨'}** (S1 평균 {dec['unseen_mean_s1']:.1f} vs BASE2 {dec['unseen_mean_base2']:.1f}; 시드별 낮음 {dec['per_seed_lower']})", '',
          f"전체 과실 짝 비교 (시드 짝 합침): S1 만 {pt['a_only']} / BASE2 만 {pt['b_only']}, p={pt['p']:.3g}; S1 만 {pr['a_only']} / r2 만 {pr['b_only']}, p={pr['p']:.3g}", '',
          f"**채택 판정: 요약 {dec['summary_s1']:.4f} vs r2 {dec['summary_r2']:.4f} ({'통과' if dec['pass_summary'] else '실패'}), "
          f"과실 {dec['fault_s1']:.1f} vs r2 {dec['fault_r2']:.1f} ({'통과' if dec['pass_fault'] else '실패'}) → {'S1 채택 (' + dec['median_seed'] + ' → student_s1.pt)' if dec['adopted'] else 'r2 유지'}**"]
open('logs/table_s1.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
