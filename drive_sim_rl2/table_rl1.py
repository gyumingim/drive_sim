"""rl1 table + decision (rules in decisions.md, written before results). Inputs data/eval_s/{r2_s4,expert,rl_s0..2,ctl_s0..2}_evalr1.json.
Outputs logs/table_rl1.md, data/eval_s/decision_rl1.json; if RL passes D1-D4 the chosen seed is copied to data/student_rl1.pt."""
import json, math, os, shutil, time, hashlib
import numpy as np

FAM = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
KO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5갈래')
ARMS = dict(rl=[f'rl_s{k}' for k in range(3)], ctl=[f'ctl_s{k}' for k in range(3)])
L = lambda n: json.load(open(f'data/eval_s/{n}_evalr1.json', encoding='utf-8'))
E = {n: L(n) for n in ['r2_s4', 'expert'] + ARMS['rl'] + ARMS['ctl']}


def rows(n, fam):
    out = {}
    for sl, d in E[n]['sets'].items():
        if d['family'] == fam:
            for r in d['per_seed']:
                out[(sl, r['seed'])] = r['out']
    return out


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a, b, fam, what):
    A, B = rows(a, fam), rows(b, fam); ks = sorted(A)
    assert set(ks) == set(B), (a, b, fam)
    bad = (lambda o: o != 'ok') if what == 'fail' else (lambda o: o == 'fault')
    x = sum(bad(A[k]) and not bad(B[k]) for k in ks); y = sum(bad(B[k]) and not bad(A[k]) for k in ks)
    return x, y   # x = only a bad, y = only b bad


F = {n: E[n]['families'] for n in E}; T = {n: E[n]['total'] for n in E}
r2 = 'r2_s4'
res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs={n: dict(file=f'data/eval_s/{n}_evalr1.json', created=E[n]['created'], ckpt=E[n]['ckpt']) for n in E},
           rules='decisions.md (16:00, snapshot logs/decisions_snapshot_*)', arms={})
md = ['# rl1 EVAL-R1 table (4,750 episodes, same seeds) — success % (at-fault episodes)', '']
hdr = '| family | r2 | RL mean [range] (fault per seed) | control mean [range] (fault per seed) | expert | RL−r2 | ctl−r2 |'
md += [hdr, '|' + '---|' * 7]
for f in FAM:
    def arm(a):
        v = [100 * F[n][f]['success'] for n in ARMS[a]]
        return np.mean(v), min(v), max(v), '/'.join(str(F[n][f]['fault']) for n in ARMS[a])
    ra, ca = arm('rl'), arm('ctl')
    md.append(f"| {KO[f]} | {100 * F[r2][f]['success']:.1f} ({F[r2][f]['fault']}) | {ra[0]:.1f} [{ra[1]:.1f}–{ra[2]:.1f}] ({ra[3]}) | {ca[0]:.1f} [{ca[1]:.1f}–{ca[2]:.1f}] ({ca[3]}) | "
              f"{100 * F['expert'][f]['success']:.1f} ({F['expert'][f]['fault']}) | {ra[0] - 100 * F[r2][f]['success']:+.1f} | {ca[0] - 100 * F[r2][f]['success']:+.1f} |")
for key, lab, sc in (('summary_score', 'summary score', 100), ('total_fault_rate', 'total at-fault %', 100)):
    rv = [sc * T[n][key] for n in ARMS['rl']]; cv = [sc * T[n][key] for n in ARMS['ctl']]
    md.append(f"| {lab} | {sc * T[r2][key]:.2f} | {np.mean(rv):.2f} [{min(rv):.2f}–{max(rv):.2f}] | {np.mean(cv):.2f} [{min(cv):.2f}–{max(cv):.2f}] | {sc * T['expert'][key]:.2f} | | |")
md += ['', '## timeouts / post-turn violations / unsignalised sub-types', '', '| | r2 | ' + ' | '.join(ARMS['rl'] + ARMS['ctl']) + ' | expert |', '|' + '---|' * 9]
for lab, fn in (('timeouts (all)', lambda n: sum(F[n][f]['timeout'] for f in FAM)), ('uns timeouts', lambda n: F[n]['uns']['timeout']),
                ('uns unavoidable coll.', lambda n: F[n]['uns']['unavoid']), ('unseen off-route', lambda n: F[n]['unseen']['off']),
                ('post-turn viol.', lambda n: F[n]['clo']['postturn_viol']), ('total at-fault', lambda n: T[n]['total_fault'])) + tuple(
        (f'uns {k} ok/n (fault)', (lambda k: lambda n: f"{F[n]['uns']['by_' + k]['ok']}/{F[n]['uns']['by_' + k]['n']} ({F[n]['uns']['by_' + k]['fault']})")(k))
        for k in ('allway', 'minor_stop', 'unprot_left', 'priority')):
    md.append(f'| {lab} | {fn(r2)} | ' + ' | '.join(str(fn(n)) for n in ARMS['rl'] + ARMS['ctl']) + f" | {fn('expert')} |")

for a in ('rl', 'ctl'):
    ns = ARMS[a]
    d1 = {f: round(float(np.mean([100 * F[n][f]['success'] for n in ns]) - 100 * F[r2][f]['success']), 2) for f in FAM}
    D1 = all(v >= -2.0 for v in d1.values())
    fr = float(np.mean([T[n]['total_fault_rate'] for n in ns])); D2 = fr <= T[r2]['total_fault_rate']
    pv = [F[n]['clo']['postturn_viol'] for n in ns]; D3 = max(pv) - min(pv) <= 2
    xb = sum(paired(r2, n, 'uns', 'fault')[0] for n in ns); xc = sum(paired(r2, n, 'uns', 'fault')[1] for n in ns)   # r2-only faults, arm-only faults
    p4 = mcn(xb, xc); D4 = xb > xc and p4 < 0.1
    mc = {n: {f: dict(fail=paired(r2, n, f, 'fail'), fault=paired(r2, n, f, 'fault'), p_fail=round(mcn(*paired(r2, n, f, 'fail')), 4),
                      p_fault=round(mcn(*paired(r2, n, f, 'fault')), 4)) for f in FAM} for n in ns}
    res['arms'][a] = dict(D1=D1, d1_pp=d1, D2=D2, fault_rate_mean=round(fr, 5), r2_fault_rate=T[r2]['total_fault_rate'], D3=D3, postturn=pv,
                          D4=D4, uns_fault_pooled=dict(r2_only=xb, arm_only=xc, p=round(p4, 4)), passed=bool(D1 and D2 and D3 and D4), mcnemar_vs_r2=mc)
    md += ['', f'## {a.upper()} rule check', f'- D1 (every family ≥ r2 − 2 pp): {"PASS" if D1 else "FAIL"} — worst {min(d1, key=d1.get)} {min(d1.values()):+.2f} pp',
           f'- D2 (mean at-fault {100 * fr:.2f} % ≤ r2 {100 * T[r2]["total_fault_rate"]:.2f} %): {"PASS" if D2 else "FAIL"}',
           f'- D3 (post-turn viol. range {pv}): {"PASS" if D3 else "FAIL"}',
           f'- D4 (uns at-fault pooled: r2-only {xb} vs {a}-only {xc}, McNemar p {p4:.4f}): {"PASS" if D4 else "FAIL"}',
           '', f'McNemar vs r2 per seed (failures "r2 only / {a} only" p):', '', '| family | ' + ' | '.join(ns) + ' |', '|' + '---|' * 4]
    for f in FAM:
        md.append(f'| {KO[f]} | ' + ' | '.join(f"{mc[n][f]['fail'][0]}/{mc[n][f]['fail'][1]} ({mc[n][f]['p_fail']:.3g}); fault {mc[n][f]['fault'][0]}/{mc[n][f]['fault'][1]}" for n in ns) + ' |')
# RL vs control (seed k <-> k), pooled failures per family
md += ['', '## RL vs control (seed k ↔ k, pooled over 3 pairs): failures "RL only / control only" (p)', '']
rc = {}
for f in FAM:
    x = sum(paired(r, c, f, 'fail')[0] for r, c in zip(ARMS['rl'], ARMS['ctl'])); y = sum(paired(r, c, f, 'fail')[1] for r, c in zip(ARMS['rl'], ARMS['ctl']))
    rc[f] = dict(rl_only=x, ctl_only=y, p=round(mcn(x, y), 4)); md.append(f'- {KO[f]}: {x}/{y} (p {mcn(x, y):.3g})')
res['rl_vs_ctl'] = rc
# adoption
adopt = None
if res['arms']['rl']['passed']:
    ok = [n for n in ARMS['rl'] if all(100 * (F[n][f]['success'] - F[r2][f]['success']) >= -2.0 for f in FAM) and T[n]['total_fault_rate'] <= T[r2]['total_fault_rate']]
    if ok:
        adopt = sorted(ok, key=lambda n: (-T[n]['summary_score'], T[n]['total_fault']))[0]
        shutil.copy(f'data/{adopt}.pt', 'data/student_rl1.pt')
        res['sha256'] = hashlib.sha256(open('data/student_rl1.pt', 'rb').read()).hexdigest()
res['adopted'] = adopt
res['decision'] = f'ADOPT {adopt} -> data/student_rl1.pt (rl1)' if adopt else 'NO ADOPTION: r2 stays official'
md += ['', f"## Decision: {res['decision']}"]
json.dump(res, open('data/eval_s/decision_rl1.json', 'w'), indent=1)
open('logs/table_rl1.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md))
