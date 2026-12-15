"""d1 tables + decision (decisions.md section 6 + M3: decide on EVAL-R2 only; EVAL-NPC reported). -> logs/table_d1.md, data/eval_s/decision_d1.json,
data/student_d1.pt (median seed of the adopted arm, or BASE if BASE passes vs r2 and no arm passes vs BASE)."""
import json, os, shutil, time, hashlib
import numpy as np
import d1run
ARMS = dict(base=(10, 11, 12), p=(13, 14, 15), mc=(16, 17, 18), all=(19, 20, 21))
FAMS = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
NF = ['uns', 'y5', 'rot', 'obs']
KO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5', y5='Y·5 (무신호)')


def load(n, suite):
    f = f'data/eval_s/{n}_{suite}.json'
    return json.load(open(f, encoding='utf-8')) if os.path.exists(f) else None


def eps(E, fams=None):
    """{(slice, seed): out} restricted to families."""
    return {(sl, r['seed']): r['out'] for sl, d in E['sets'].items() if fams is None or d['family'] in fams for r in d['per_seed']}


def mr(v):
    return f'{np.mean(v):.4g} [{min(v):.4g}–{max(v):.4g}]'


def paired(A, B, fams):
    """A, B lists of jsons (seed pairs). fault discordance pooled + per seed: (#episodes fault only in B(arm), only in A(base))."""
    per = []
    for a, b in zip(A, B):
        ea, eb = eps(a, fams), eps(b, fams); assert set(ea) == set(eb)
        x = sum(eb[k] == 'fault' and ea[k] != 'fault' for k in ea); y = sum(ea[k] == 'fault' and eb[k] != 'fault' for k in ea)
        per.append((x, y, sum(v == 'fault' for v in eb.values()) < sum(v == 'fault' for v in ea.values())))
    X, Y = sum(p[0] for p in per), sum(p[1] for p in per)
    return dict(arm_only=X, base_only=Y, p=round(d1run.mcnemar(X, Y), 4), per_seed=[[p[0], p[1]] for p in per], seeds_lower=sum(p[2] for p in per))


def fault(E, fams):
    return sum(E['families'][f]['fault'] for f in fams if f in E['families'])


def judge(A, B, fam_list):
    """arm A (3 jsons) vs reference B (3 jsons): D1-D4."""
    d1 = {f: round(100 * (np.mean([e['families'][f]['success'] for e in A]) - np.mean([e['families'][f]['success'] for e in B])), 2) for f in fam_list}
    tA = [e['total']['total_fault'] for e in A]; tB = [e['total']['total_fault'] for e in B]
    pt = paired(B, A, None)
    uA = [fault(e, ['uns', 'unseen']) for e in A]; uB = [fault(e, ['uns', 'unseen']) for e in B]
    pu = paired(B, A, ['uns', 'unseen'])
    pv = [e['families']['clo'].get('postturn_viol', 0) for e in A]
    D1 = all(v >= -2.0 for v in d1.values())
    D2 = np.mean(tA) < np.mean(tB) and pt['p'] < 0.1 and pt['seeds_lower'] >= 2 and pt['arm_only'] < pt['base_only']
    D3 = max(pv) - min(pv) <= 2
    D4 = np.mean(uA) < np.mean(uB) and pu['p'] < 0.1 and pu['seeds_lower'] >= 2 and pu['arm_only'] < pu['base_only']
    return dict(D1=bool(D1), D2=bool(D2), D3=bool(D3), D4=bool(D4), adopt=bool(D1 and D2 and D3 and D4), d1_pp=d1, worst_pp=min(d1.values()),
                total_fault=[tA, tB], total_test=pt, unsig_y5_fault=[uA, uB], unsig_y5_test=pu, postturn_viol=pv,
                summary=[[e['total']['summary_score'] for e in A], [e['total']['summary_score'] for e in B]])


def median_seed(names, E):
    k = sorted(names, key=lambda n: (E[n]['total']['total_fault'], -E[n]['total']['summary_score']))
    return k[1]


if __name__ == '__main__':
    R2 = ['r2_s3', 'r2_s4', 'r2_s5']
    E = {n: load(n, 'evalr2') for n in R2 + ['expert'] + [f'd1_{a}_s{s}' for a, ss in ARMS.items() for s in ss]}
    N = {n: load(n, 'npc') for n in E}
    have = {a: [f'd1_{a}_s{s}' for s in ss] for a, ss in ARMS.items() if all(E.get(f'd1_{a}_s{s}') for s in ss)}
    shas = {E[n]['set_sha256'] for n in E if E[n]}
    assert len(shas) == 1 and list(shas)[0].startswith('26f57749'), shas
    L = [f'# d1 표 (EVAL-R2, set {list(shas)[0][:8]}) — 만든 시각 {time.strftime("%Y-%m-%d %H:%M")}', '']
    cols = [('r2', R2)] + [(a, have[a]) for a in ARMS if a in have]
    L.append('| 계열 | ' + ' | '.join(c for c, _ in cols) + ' | 선생님 |'); L.append('|' + '---|' * (len(cols) + 2))
    for f in FAMS:
        L.append(f'| {KO[f]} | ' + ' | '.join(mr([100 * E[n]['families'][f]['success'] for n in ns]) for _, ns in cols) + f" | {100 * E['expert']['families'][f]['success']:.1f} |")
    L.append('| 요약 % | ' + ' | '.join(mr([100 * E[n]['total']['summary_score'] for n in ns]) for _, ns in cols) + f" | {100 * E['expert']['total']['summary_score']:.1f} |")
    L.append('| 전체 과실 판 | ' + ' | '.join(mr([E[n]['total']['total_fault'] for n in ns]) for _, ns in cols) + f" | {E['expert']['total']['total_fault']} |")
    L.append('| 무신호+Y·5 과실 | ' + ' | '.join(mr([fault(E[n], ['uns', 'unseen']) for n in ns]) for _, ns in cols) + f" | {fault(E['expert'], ['uns', 'unseen'])} |")
    L.append('| 4방향 과실 | ' + ' | '.join(mr([E[n]['families']['uns']['by_allway']['fault'] for n in ns]) for _, ns in cols) + f" | {E['expert']['families']['uns']['by_allway']['fault']} |")
    L.append('| 시간 초과 | ' + ' | '.join(mr([E[n]['total']['total_timeout'] for n in ns]) for _, ns in cols) + f" | {E['expert']['total']['total_timeout']} |")
    L.append('| 전환 뒤 위반 | ' + ' | '.join(str([E[n]['families']['clo'].get('postturn_viol', 0) for n in ns]) for _, ns in cols) + ' | |')
    dec = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs={n: dict(file=f'data/eval_s/{n}_evalr2.json', created=E[n]['created']) for n in E if E[n]}, arms={})
    if 'base' in have:
        B = [E[n] for n in have['base']]
        for a in ('p', 'mc', 'all'):
            if a in have:
                dec['arms'][a] = judge([E[n] for n in have[a]], B, FAMS)
        if 'all' in have and 'mc' in have:
            dec['all_vs_mc'] = judge([E[n] for n in have['all']], [E[n] for n in have['mc']], FAMS)
        dec['base_vs_r2'] = judge(B, [E[n] for n in R2], FAMS)
        ad = [a for a in ('p', 'mc', 'all') if dec['arms'].get(a, {}).get('adopt')]
        if ad:
            arm = min(ad, key=lambda a: (np.mean(dec['arms'][a]['total_fault'][0]), ['p', 'mc', 'all'].index(a)))
        elif dec['base_vs_r2']['adopt']:
            arm = 'base'
        else:
            arm = None
        dec['adopted_arm'] = arm
        if arm and os.path.exists('diag/HOLD'):   # 2026-12-14 coordinator: BASE regressed vs r2 -> no adoption until diagnosed
            dec['hold'] = open('diag/HOLD', encoding='utf-8').read().strip(); dec['adopted_arm_if_no_hold'] = arm; dec['adopted_arm'] = arm = None
        if arm:
            m = median_seed(have[arm], E); dec['official'] = m
            shutil.copy(f'data/{m}.pt', 'data/student_d1.pt'); dec['official_sha256'] = hashlib.sha256(open('data/student_d1.pt', 'rb').read()).hexdigest()
        else:
            dec['official'] = None
            if os.path.exists('data/student_d1.pt'):
                os.remove('data/student_d1.pt')
        L += ['', '## 판정 (BASE 대비; 기준 BASE 3 시드)', '| 군 | D1 최악 pp | D2 과실 (군/BASE) p, 낮은 시드 | D3 범위 | D4 무신호+Y5 p | 채택 |', '|---|---|---|---|---|---|']
        for a, j in list(dec['arms'].items()) + [('BASE vs r2', dec['base_vs_r2'])] + ([('+ALL vs +MC', dec['all_vs_mc'])] if 'all_vs_mc' in dec else []):
            L.append(f"| {a} | {j['worst_pp']} | {np.mean(j['total_fault'][0]):.1f}/{np.mean(j['total_fault'][1]):.1f} p {j['total_test']['p']} ({j['total_test']['seeds_lower']}/3) | "
                     f"{j['postturn_viol']} | {np.mean(j['unsig_y5_fault'][0]):.1f}/{np.mean(j['unsig_y5_fault'][1]):.1f} p {j['unsig_y5_test']['p']} ({j['unsig_y5_test']['seeds_lower']}/3) | {'예' if j['adopt'] else '아니오'} |")
        L += ['', f"채택 군: {dec['adopted_arm']}, 공식 파일: {dec['official']}"]
    # EVAL-NPC (secondary)
    if all(N.get(n) for n in R2 + ['expert']):
        L += ['', '## EVAL-NPC (보조, 성격 NPC) 과실 판 / 성공 %', '| 계열 | ' + ' | '.join(c for c, _ in cols) + ' | 선생님 |', '|' + '---|' * (len(cols) + 2)]
        for f in NF:
            L.append(f'| {KO[f]} | ' + ' | '.join((mr([N[n]['families'][f]['fault'] for n in ns]) + ' / ' + mr([100 * N[n]['families'][f]['success'] for n in ns])) if all(N.get(n) for n in ns) else '-' for _, ns in cols)
                     + f" | {N['expert']['families'][f]['fault']} / {100 * N['expert']['families'][f]['success']:.1f} |")
        npc = {}
        if 'base' in have and all(N.get(n) for n in have['base']):
            for a in ('p', 'mc', 'all'):
                if a in have and all(N.get(n) for n in have[a]):
                    npc[a] = paired([N[n] for n in have['base']], [N[n] for n in have[a]], None)
                    npc[a]['fault'] = [[sum(v['fault'] for v in N[n]['families'].values()) for n in have[a]], [sum(v['fault'] for v in N[n]['families'].values()) for n in have['base']]]
            npc['base_vs_r2'] = paired([N[n] for n in R2], [N[n] for n in have['base']], None)
            npc['base_vs_r2']['fault'] = [[sum(v['fault'] for v in N[n]['families'].values()) for n in have['base']], [sum(v['fault'] for v in N[n]['families'].values()) for n in R2]]
            L += ['', '| EVAL-NPC 과실 | 군 / 기준 | 짝 p | 낮은 시드 |', '|---|---|---|---|']
            for a, j in npc.items():
                L.append(f"| {a} | {j['fault'][0]} / {j['fault'][1]} | {j['p']} | {j['seeds_lower']}/3 |")
        dec['npc'] = npc
    json.dump(dec, open('data/eval_s/decision_d1.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=str)
    open('logs/table_d1.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))
