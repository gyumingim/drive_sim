"""Paired analysis clean vs distractor (decisions.md 5). Writes logs/table_ds1.md + data/analysis_ds1.json."""
import json, math, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
FAMS = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
FKO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5')
GROUPS = dict(s1=[('s1_s31', '../drive_sim_s1/data/eval_s/s1_s31_evalr2.json'), ('s1_s32', '../drive_sim_s1/data/eval_s/s1_s32_evalr2.json'),
                  ('s1_s33', '../drive_sim_s1/data/eval_s/s1_s33_evalr2.json')],
              r2=[('r2_s3', '../drive_sim_d1/data/eval_s/r2_s3_evalr2.json'), ('r2_s4', '../drive_sim_d1/data/eval_s/r2_s4_evalr2.json'),
                  ('r2_s5', '../drive_sim_d1/data/eval_s/r2_s5_evalr2.json')],
              expert=[('expert', '../drive_sim_d1/data/eval_s/expert_evalr2.json')])
CONDS = [('D-all', 'all'), ('D-car', 'third'), ('D-ped', 'third'), ('D-park', 'third'), ('D-obj', 'third')]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def rows(fn):
    d = json.load(open(fn, encoding='utf-8'))
    return {(sl, r['seed']): dict(r, fam=v['family']) for sl, v in d['sets'].items() for r in v['per_seed']}, d


def pair(C, G, keys):
    fail = lambda r: r['out'] != 'ok'
    o = dict(n=len(keys), ok_c=sum(C[k]['out'] == 'ok' for k in keys), ok_g=sum(G[k]['out'] == 'ok' for k in keys),
             fault_c=sum(C[k]['out'] == 'fault' for k in keys), fault_g=sum(G[k]['out'] == 'fault' for k in keys),
             to_c=sum(C[k]['out'] == 'timeout' for k in keys), to_g=sum(G[k]['out'] == 'timeout' for k in keys),
             worse=sum(fail(G[k]) and not fail(C[k]) for k in keys), better=sum(fail(C[k]) and not fail(G[k]) for k in keys),
             fworse=sum(G[k]['out'] == 'fault' and C[k]['out'] != 'fault' for k in keys), fbetter=sum(C[k]['out'] == 'fault' and G[k]['out'] != 'fault' for k in keys),
             changed=sum(C[k]['out'] != G[k]['out'] for k in keys))
    S = [G[k]['ds'] for k in keys if G[k].get('ds')]
    cfn = sum(s['cf_n'] for s in S)
    o.update(cf_n=cfn, cf_mean=sum(s['cf_sum'] for s in S) / max(1, cfn), cf_big=sum(s['cf_big'] for s in S) / max(1, cfn),
             cf_dlen=sum(s['cf_dlen'] for s in S) / max(1, cfn), steps=sum(s['steps'] for s in S),
             seen=sum(s['seen_steps'] for s in S) / max(1, sum(s['steps'] for s in S)),
             drop_car=sum(s['drop_car'] for s in S), drop_ped=sum(s['drop_ped'] for s in S),
             runs_drop=sum(1 for s in S if s['drop_car'] or s['drop_ped'] or s['drop_obj']))
    return o


def sumd(L):
    out = {k: sum(x[k] for x in L) for k in L[0] if k not in ('cf_mean', 'cf_big', 'cf_dlen', 'seen')}
    cfn = max(1, out['cf_n'])
    out['cf_mean'] = sum(x['cf_mean'] * x['cf_n'] for x in L) / cfn; out['cf_big'] = sum(x['cf_big'] * x['cf_n'] for x in L) / cfn
    out['cf_dlen'] = sum(x['cf_dlen'] * x['cf_n'] for x in L) / cfn; out['seen'] = sum(x['seen'] * x['steps'] for x in L) / max(1, out['steps'])
    return out


A = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs={}, res={})
for g, models in GROUPS.items():
    for cond, sub in CONDS:
        per = []
        for name, clean_fn in models:
            fn = f'data/eval/{name}_{cond}_{sub}.json'
            if not os.path.exists(fn):
                continue
            C, dc = rows(clean_fn); G, dg = rows(fn)
            A['inputs'][fn] = dict(created=dg['created'], clean=clean_fn, clean_created=dc['created'])
            keys = sorted(G)
            r = dict(seed=name, all=pair(C, G, keys), fam={f: pair(C, G, [k for k in keys if G[k]['fam'] == f]) for f in FAMS})
            if cond == 'D-all':   # the same runs as the 1/3 single-type subsets, for comparison
                k3 = [k for k in keys if (k[1] % 1_000_000) % 3 == 0]
                r['all_third'] = pair(C, G, k3)
            per.append(r)
        if not per:
            continue
        pooled = sumd([p['all'] for p in per])
        pf = {f: sumd([p['fam'][f] for p in per]) for f in FAMS}
        res = dict(seeds=per, pooled=pooled, fam=pf, n_seeds=len(per))
        pooled['p_fail'] = mcnemar(pooled['worse'], pooled['better']); pooled['p_fault'] = mcnemar(pooled['fworse'], pooled['fbetter'])
        for f in FAMS:
            pf[f]['p_fail'] = mcnemar(pf[f]['worse'], pf[f]['better']); pf[f]['p_fault'] = mcnemar(pf[f]['fworse'], pf[f]['fbetter'])
            pf[f]['dirs'] = [('+' if p['fam'][f]['worse'] > p['fam'][f]['better'] else '-' if p['fam'][f]['worse'] < p['fam'][f]['better'] else '0') for p in per]
        dirs = [('+' if p['all']['worse'] > p['all']['better'] else '-' if p['all']['worse'] < p['all']['better'] else '0') for p in per]
        fdirs = [p['all']['fault_g'] - p['all']['fault_c'] for p in per]
        pooled['dirs'] = dirs; pooled['fault_delta_by_seed'] = fdirs
        for p in per:
            p['all']['p_fail'] = mcnemar(p['all']['worse'], p['all']['better']); p['all']['p_fault'] = mcnemar(p['all']['fworse'], p['all']['fbetter'])
        res['sensitive_rule'] = bool(len(per) == 3 and ((pooled['p_fail'] < 0.05 and all(d == '+' for d in dirs)) or (sum(fdirs) >= 10 and all(x > 0 for x in fdirs))))
        res['sensitive_family_explor'] = [f for f in FAMS if len(per) == 3 and pf[f]['p_fail'] < 0.05 and all(d == '+' for d in pf[f]['dirs'])]
        A['res'][f'{g}|{cond}'] = res
json.dump(A, open('data/analysis_ds1.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# ---------------- markdown
L = [f'# ds1 결과 표 (자동 생성 {A["created"]})', '', '깨끗한 판 = 기존 EVAL-R2 json (재현 확인: logs/repro.json). 짝 = 같은 모델·같은 판. '
     '나빠짐/좋아짐 = 깨끗한 판과 결과(성공 여부)가 반대로 바뀐 판 수 (세 시드 합). p = McNemar 정확 (양측). '
     'Δ행동 = 같은 상태에서 방해물을 뺀 계획과의 경로점 평균 거리 (m, 방해물이 보이는 스텝). 큰 Δ = 경로점 하나라도 0.5 m 넘게 다른 스텝 비율.', '']
for g in ('s1', 'r2', 'expert'):
    for cond, sub in CONDS:
        key = f'{g}|{cond}'
        if key not in A['res']:
            continue
        R = A['res'][key]; P = R['pooled']; ns = R['n_seeds']
        L += [f'## {g} × {cond} ({"전체 5,400 판" if sub == "all" else "1/3 표본 1,800 판"} × {ns} 시드)', '']
        if g != 'expert':
            L += [f'- 판정 (사전 규칙): **{"민감함" if R["sensitive_rule"] else "민감하다는 증거 없음"}**. 실패 나빠짐/좋아짐 {P["worse"]}/{P["better"]} (p={P["p_fail"]:.3g}, 시드별 방향 {"".join(P["dirs"])}), '
                  f'과실 시드별 변화 {P["fault_delta_by_seed"]} (과실 나빠짐/좋아짐 {P["fworse"]}/{P["fbetter"]}, p={P["p_fault"]:.3g}).',
                  f'- 가족별 탐색 (p<0.05, 세 시드 같은 방향): {", ".join(FKO[f] for f in R["sensitive_family_explor"]) or "없음"}.', '']
        L += ['| 가족 | 판/시드 | 성공 깨끗 % | 성공 방해 % | 과실 깨끗→방해 (시드 평균) | 시간초과 깨끗→방해 | 나빠짐/좋아짐 | p | 시드 방향 | Δ행동 m | 큰 Δ % | 계획 길이 차 m | 보인 스텝 % |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for f in FAMS + ['합계']:
            x = R['fam'][f] if f != '합계' else P
            if x['n'] == 0:
                continue
            dirs = ''.join(x['dirs']) if 'dirs' in x else ''
            L.append(f"| {FKO.get(f, f)} | {x['n'] // ns} | {100 * x['ok_c'] / x['n']:.1f} | {100 * x['ok_g'] / x['n']:.1f} | {x['fault_c'] / ns:.1f}→{x['fault_g'] / ns:.1f} | "
                     f"{x['to_c'] / ns:.1f}→{x['to_g'] / ns:.1f} | {x['worse']}/{x['better']} | {x['p_fail']:.3g} | {dirs} | {x['cf_mean']:.3f} | {100 * x['cf_big']:.2f} | {x['cf_dlen']:+.3f} | {100 * x['seen']:.0f} |")
        if cond == 'D-all' and g != 'expert':
            T = sumd([s['all_third'] for s in R['seeds']])
            L += ['', f'같은 1/3 판만 (종류별 조건과 비교용): 나빠짐/좋아짐 {T["worse"]}/{T["better"]} (p={mcnemar(T["worse"], T["better"]):.3g}), 과실 {T["fault_c"]}→{T["fault_g"]} (3 시드 합), Δ행동 {T["cf_mean"]:.3f} m, 큰 Δ {100 * T["cf_big"]:.2f} %.']
        L += ['', '시드별: ' + '; '.join(f"{s['seed']} 나빠짐/좋아짐 {s['all']['worse']}/{s['all']['better']} p={s['all']['p_fail']:.3g}, 과실 {s['all']['fault_c']}→{s['all']['fault_g']}, 바뀐 판 {s['all']['changed']}, 넘침 판 {s['all']['runs_drop']}" for s in R['seeds']), '']
open('logs/table_ds1.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L[:12]))
