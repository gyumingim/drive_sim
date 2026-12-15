"""r2 tables + decision rule (decisions.md 5). Reads data/eval_s/{s12,expert,r1b_s0..2,r2_s3..5}_evalr1.json -> logs/table_r2.md, data/eval_s/decision_r2.json;
copies the chosen seed to data/student_r2.pt if the rule passes. McNemar vs s12 and vs r1b (r2_sK vs r1b_s(K-3))."""
import json, os, shutil, time, math, hashlib
import numpy as np
import evalr1
FO = evalr1.FAMILY_ORDER
FK = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5갈래')
L = lambda n: json.load(open(f'data/eval_s/{n}_evalr1.json', encoding='utf-8'))
E = {n: L(n) for n in ['s12', 'expert', 'r1b_s0', 'r1b_s1', 'r1b_s2', 'r2_s3', 'r2_s4', 'r2_s5'] if os.path.exists(f'data/eval_s/{n}_evalr1.json')}
SEEDS = [n for n in ('r2_s3', 'r2_s4', 'r2_s5') if n in E]
R1B = ['r1b_s0', 'r1b_s1', 'r1b_s2']


def binom_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def rows(n, fam):
    out = {}
    for sl, d in E[n]['sets'].items():
        if d['family'] == fam:
            for r in d['per_seed']:
                out[(sl, r['seed'])] = r
    return out


def mcn(a, b, fam, key):
    ra, rb = rows(a, fam), rows(b, fam)
    hit = (lambda o: o != 'ok') if key == 'fail' else (lambda o: o == 'fault')
    oa = sum(hit(ra[k]['out']) and not hit(rb[k]['out']) for k in ra); ob = sum(hit(rb[k]['out']) and not hit(ra[k]['out']) for k in ra)
    return oa, ob, round(binom_p(oa, ob), 4)


def pt(n):
    return sum(E[n]['families']['clo'].get('postturn_viol', 0) for _ in [0])


res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs={n: dict(ckpt=E[n]['ckpt'], created=E[n]['created']) for n in E}, seeds=SEEDS)
lines = ['# EVAL-R1 표 r2 (' + res['created'] + ')', '', '성공률 % (과실 판 수). r2 = 3 시드 평균 [최소–최대]. r1b = 3 시드 평균.', '',
         '| 계열 | 판 | s12 | 선생님 | ' + ' | '.join(SEEDS) + ' | r1b 평균 | r2 평균 [범위] | r2−s12 (pp) | r2−r1b (pp) |', '|---' * (8 + len(SEEDS)) + '|']
fam_ok = {}
for f in FO:
    n = E['s12']['families'][f]['n']
    s12 = 100 * E['s12']['families'][f]['success']; ex = 100 * E['expert']['families'][f]['success'] if 'expert' in E else float('nan')
    sv = [100 * E[s]['families'][f]['success'] for s in SEEDS]; m = float(np.mean(sv)) if sv else float('nan')
    fam_ok[f] = dict(s12=round(s12, 2), r2_mean=round(m, 2), r2_seeds=[round(x, 2) for x in sv], diff=round(m - s12, 2), pass_=bool(m >= s12 - 2.0))
    cell = lambda nn: f"{100 * E[nn]['families'][f]['success']:.1f} ({E[nn]['families'][f]['fault']})"
    rb = float(np.mean([100 * E[s]['families'][f]['success'] for s in R1B])); fam_ok[f]['r1b_mean'] = round(rb, 2)
    lines.append(f'| {FK[f]} | {n} | {cell("s12")} | ' + (cell('expert') if 'expert' in E else '-') + ' | ' + ' | '.join(cell(s) for s in SEEDS) +
                 f' | {rb:.1f} | {m:.1f} [{min(sv):.1f}–{max(sv):.1f}] | {m - s12:+.1f} | {m - rb:+.1f} |')
tot = {n: E[n]['total'] for n in E}
r1_fr = float(np.mean([tot[s]['total_fault_rate'] for s in SEEDS])); r1_sc = float(np.mean([tot[s]['summary_score'] for s in SEEDS]))
lines += ['', '| 요약 | s12 | 선생님 | ' + ' | '.join(SEEDS) + ' | r1b 평균 | r2 평균 |', '|---' * (5 + len(SEEDS)) + '|',
          f'| 요약 점수 (8 계열 평균 성공 %) | {100 * tot["s12"]["summary_score"]:.2f} | {100 * tot["expert"]["summary_score"]:.2f} | ' + ' | '.join(f'{100 * tot[s]["summary_score"]:.2f}' for s in SEEDS) + f' | {100 * np.mean([tot[s]["summary_score"] for s in R1B]):.2f} | {100 * r1_sc:.2f} |',
          f'| 전체 과실률 % (과실 판/4,750) | {100 * tot["s12"]["total_fault_rate"]:.2f} ({tot["s12"]["total_fault"]}) | {100 * tot["expert"]["total_fault_rate"]:.2f} ({tot["expert"]["total_fault"]}) | ' +
          ' | '.join(f'{100 * tot[s]["total_fault_rate"]:.2f} ({tot[s]["total_fault"]})' for s in SEEDS) + f' | {100 * np.mean([tot[s]["total_fault_rate"] for s in R1B]):.2f} | {100 * r1_fr:.2f} |']
c = {n: E[n]['families']['clo'] for n in E}
lines += ['', '| 막다른 길 | s12 | 선생님 | ' + ' | '.join(SEEDS) + ' |', '|---' * (3 + len(SEEDS)) + '|']
for k, kk in (('turnaround_n', '방향 전환 판'), ('turnaround_ok', '전환 성공'), ('postturn_viol', '전환 뒤 위반'), ('postturn_fault', '전환 뒤 과실')):
    lines.append(f'| {kk} | ' + ' | '.join(str(c[n].get(k)) for n in ['s12', 'expert'] + SEEDS) + ' |')
lines += ['', '| 시간 초과 판 (계열 합) | ' + ' | '.join(f'{n}: {sum(E[n]["families"][f]["timeout"] for f in FO)}' for n in ['s12', 'expert'] + R1B + SEEDS) + ' |']
lines += ['', '| 장애물 조각 (성공/판, 과실, 시간 초과) | ' + ' | '.join(['s12', 'expert'] + R1B + SEEDS) + ' |', '|---' * (3 + len(R1B) + len(SEEDS)) + '|']
for sl in ('obs_h', 'obs_t'):
    lines.append(f'| {sl} | ' + ' | '.join(f"{E[n]['sets'][sl]['summary']['ok']}/{E[n]['sets'][sl]['summary']['n']} ({E[n]['sets'][sl]['summary']['fault']}, {E[n]['sets'][sl]['summary']['timeout']})" for n in ['s12', 'expert'] + R1B + SEEDS) + ' |')
u = {n: E[n]['families']['uns'] for n in E}
lines += ['', '| 무신호 조각 (성공/판, 과실) | s12 | 선생님 | ' + ' | '.join(SEEDS) + ' |', '|---' * (3 + len(SEEDS)) + '|']
for k, kk in (('allway', '4방향 일시정지'), ('minor_stop', '부도로 일시정지'), ('unprot_left', '비보호 좌회전'), ('priority', '우선도로')):
    lines.append(f'| {kk} | ' + ' | '.join(f"{u[n]['by_' + k]['ok']}/{u[n]['by_' + k]['n']} ({u[n]['by_' + k]['fault']})" for n in ['s12', 'expert'] + SEEDS) + ' |')
lines += ['', '짝 McNemar (같은 시드, 정확 이항, 양측): 실패 = s12만 실패 / r2만 실패 (p), 과실 = s12만 / r2만 (p)', '',
          '| 계열 | ' + ' | '.join(f'{s} 실패' for s in SEEDS) + ' | ' + ' | '.join(f'{s} 과실' for s in SEEDS) + ' |', '|---' * (1 + 2 * len(SEEDS)) + '|']
mc = {}
for f in FO:
    a = [mcn('s12', s, f, 'fail') for s in SEEDS]; b = [mcn('s12', s, f, 'fault') for s in SEEDS]; mc[f] = dict(fail=a, fault=b)
    lines.append(f'| {FK[f]} | ' + ' | '.join(f'{x[0]}/{x[1]} ({x[2]})' for x in a) + ' | ' + ' | '.join(f'{x[0]}/{x[1]} ({x[2]})' for x in b) + ' |')
PAIR = {s: R1B[int(s[-1]) - 3] for s in SEEDS}
lines += ['', '짝 McNemar vs r1b (r2_s3↔r1b_s0, s4↔s1, s5↔s2): 실패 = r1b만 실패 / r2만 실패 (p), 과실 = r1b만 / r2만 (p)', '',
          '| 계열 | ' + ' | '.join(f'{s} 실패' for s in SEEDS) + ' | ' + ' | '.join(f'{s} 과실' for s in SEEDS) + ' |', '|---' * (1 + 2 * len(SEEDS)) + '|']
mcb = {}
for f in FO:
    a = [mcn(PAIR[s], s, f, 'fail') for s in SEEDS]; b = [mcn(PAIR[s], s, f, 'fault') for s in SEEDS]; mcb[f] = dict(fail=a, fault=b)
    lines.append(f'| {FK[f]} | ' + ' | '.join(f'{x[0]}/{x[1]} ({x[2]})' for x in a) + ' | ' + ' | '.join(f'{x[0]}/{x[1]} ({x[2]})' for x in b) + ' |')
ptv = [c[s]['postturn_viol'] for s in SEEDS]
D1 = all(v['pass_'] for v in fam_ok.values()); D2 = r1_fr <= tot['s12']['total_fault_rate']; D3 = (max(ptv) - min(ptv)) <= 2
passed = D1 and D2 and D3 and len(SEEDS) == 3
best = max(SEEDS, key=lambda s: (tot[s]['summary_score'], -tot[s]['total_fault'])) if SEEDS else None
res.update(families=fam_ok, r2_fault_rate=r1_fr, s12_fault_rate=tot['s12']['total_fault_rate'], r2_summary=r1_sc, s12_summary=tot['s12']['summary_score'],
           postturn_viol=dict(zip(SEEDS, ptv)), D1=D1, D2=D2, D3=D3, passed=passed, best_seed=best, mcnemar=mc, mcnemar_vs_r1b=mcb, pairs_vs_r1b=PAIR)
lines += ['', f'## 판정 (decisions.md 5, 결과 전에 씀)', f'- D1 모든 계열 r2 평균 ≥ s12 − 2pp: **{D1}** (' + ', '.join(f'{FK[f]} {v["diff"]:+.1f}' for f, v in fam_ok.items()) + ')',
          f'- D2 전체 과실률 r2 평균 {100 * r1_fr:.2f} % ≤ s12 {100 * tot["s12"]["total_fault_rate"]:.2f} %: **{D2}**',
          f'- D3 전환 뒤 위반 시드 범위 {ptv} → {max(ptv) - min(ptv)} ≤ 2: **{D3}**', f'- **결과: {"통과" if passed else "불통과"}**' + (f' → 가장 좋은 시드 {best} → data/student_r2.pt' if passed else '')]
if passed:
    shutil.copy(f'data/{best}.pt', 'data/student_r2.pt'); res['student_r2_sha256'] = hashlib.sha256(open('data/student_r2.pt', 'rb').read()).hexdigest()
json.dump(res, open('data/eval_s/decision_r2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open('logs/table_r2.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
