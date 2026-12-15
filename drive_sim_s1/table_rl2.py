"""rl2 tables + decision (rules: decisions.md, written before results; snapshot logs/decisions_snapshot_*).
Inputs: data/eval_s/{r2_s4,r2_s3,r2_s5,expert,rl_s0..2,ctl_s0..2}_evalr1.json and the same names _int2.json.
Outputs: logs/table_rl2.md, data/eval_s/decision_rl2.json; if the RL arm passes D1-D5 the chosen seed is copied to data/student_rl2.pt."""
import json, math, shutil, time, hashlib
import numpy as np

FAM = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
KO = dict(obs='장애물', uns='무신호', rot='회전', clo='막다른 길', aly='골목', sch='어린이', sig='신호 지도', unseen='처음 보는 Y·5갈래',
          y5='Y·5갈래 (신호)', uns2_t='무신호 학습 모양', uns2_h='무신호 시험 모양', uns2_aw='4방향 일시정지')
ARMS = dict(rl=[f'rl_s{k}' for k in range(3)], ctl=[f'ctl_s{k}' for k in range(3)])
SIB = ['r2_s3', 'r2_s5']; R2 = 'r2_s4'; R2ALL = ['r2_s3', 'r2_s4', 'r2_s5']
NAMES = R2ALL + ['expert'] + ARMS['rl'] + ARMS['ctl']
E = {n: json.load(open(f'data/eval_s/{n}_evalr1.json', encoding='utf-8')) for n in NAMES}
I = {n: json.load(open(f'data/eval_s/{n}_int2.json', encoding='utf-8')) for n in NAMES}


def rows(D, n, fam=None, sl=None):
    out = {}
    for s, d in D[n]['sets'].items():
        if (fam is None or d['family'] == fam) and (sl is None or s == sl):
            for r in d['per_seed']:
                out[(s, r['seed'])] = r['out']
    return out


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(D, a, b, fam=None, what='fault', sl=None):
    A, B = rows(D, a, fam, sl), rows(D, b, fam, sl); ks = sorted(A)
    assert set(ks) == set(B), (a, b, fam, sl)
    bad = (lambda o: o != 'ok') if what == 'fail' else (lambda o: o == 'fault')
    return sum(bad(A[k]) and not bad(B[k]) for k in ks), sum(bad(B[k]) and not bad(A[k]) for k in ks)   # (only a bad, only b bad)


def stat(D, n, fam=None, sl=None):
    R = rows(D, n, fam, sl); o = list(R.values())
    return dict(n=len(o), ok=o.count('ok'), fault=o.count('fault'), timeout=o.count('timeout'), unavoid=o.count('unavoid'), red=o.count('red'),
                off=o.count('off'), success=o.count('ok') / max(1, len(o)))


F = {n: E[n]['families'] for n in NAMES}; T = {n: E[n]['total'] for n in NAMES}
res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), rules='decisions.md (+ Amendment A), snapshots logs/decisions_snapshot_*',
           inputs={n: dict(evalr1=dict(created=E[n]['created'], ckpt=E[n]['ckpt']), int2=dict(created=I[n]['created'], ckpt=I[n]['ckpt'])) for n in NAMES}, arms={})
md = ['# rl2 tables — success % (at-fault episodes)', '', f"created {res['created']}", '',
      '## EVAL-R1 (4,750 episodes, same seeds as r2_s4)', '',
      '| family | r2_s4 (official) | r2_s3 | r2_s5 | r2 3-seed mean | RL mean [range] (fault/seed) | control mean [range] (fault/seed) | expert | RL−r2_s4 | ctl−r2_s4 |',
      '|' + '---|' * 10]


def armcell(vals, faults):
    return f"{np.mean(vals):.1f} [{min(vals):.1f}–{max(vals):.1f}] ({'/'.join(map(str, faults))})"


for f in FAM:
    sv = lambda n: 100 * F[n][f]['success']
    rv = [sv(n) for n in ARMS['rl']]; cv = [sv(n) for n in ARMS['ctl']]
    md.append(f"| {KO[f]} | {sv(R2):.1f} ({F[R2][f]['fault']}) | {sv('r2_s3'):.1f} ({F['r2_s3'][f]['fault']}) | {sv('r2_s5'):.1f} ({F['r2_s5'][f]['fault']}) | "
              f"{np.mean([sv(n) for n in R2ALL]):.1f} | {armcell(rv, [F[n][f]['fault'] for n in ARMS['rl']])} | {armcell(cv, [F[n][f]['fault'] for n in ARMS['ctl']])} | "
              f"{sv('expert'):.1f} ({F['expert'][f]['fault']}) | {np.mean(rv) - sv(R2):+.1f} | {np.mean(cv) - sv(R2):+.1f} |")
for key, lab in (('summary_score', 'summary score'), ('total_fault_rate', 'total at-fault %')):
    g = lambda n: 100 * T[n][key]
    rv = [g(n) for n in ARMS['rl']]; cv = [g(n) for n in ARMS['ctl']]
    md.append(f"| {lab} | {g(R2):.2f} | {g('r2_s3'):.2f} | {g('r2_s5'):.2f} | {np.mean([g(n) for n in R2ALL]):.2f} | {np.mean(rv):.2f} [{min(rv):.2f}–{max(rv):.2f}] | "
              f"{np.mean(cv):.2f} [{min(cv):.2f}–{max(cv):.2f}] | {g('expert'):.2f} | | |")
md += ['', '## INT-2 (new pre-registered set; 2,000 unsignalized + 200 Y·5-way, full episodes)', '',
       '| set | r2_s4 | r2_s3 | r2_s5 | r2 3-seed mean | RL mean [range] (fault/seed) | control mean [range] (fault/seed) | expert |', '|' + '---|' * 8]
INT_ROWS = [('uns', 'uns', None), ('uns2_t', None, 'uns2_t'), ('uns2_h', None, 'uns2_h'), ('uns2_aw', None, 'uns2_aw'), ('y5', 'y5', None)]
res['int2'] = {}
for lab, fam, sl in INT_ROWS:
    st = {n: stat(I, n, fam, sl) for n in NAMES}; res['int2'][lab] = st
    sv = lambda n: 100 * st[n]['success']
    md.append(f"| {KO.get(lab, lab)}{' (all 2,000)' if lab == 'uns' else ''} | {sv(R2):.1f} ({st[R2]['fault']}) | {sv('r2_s3'):.1f} ({st['r2_s3']['fault']}) | "
              f"{sv('r2_s5'):.1f} ({st['r2_s5']['fault']}) | {np.mean([sv(n) for n in R2ALL]):.1f} | "
              f"{armcell([sv(n) for n in ARMS['rl']], [st[n]['fault'] for n in ARMS['rl']])} | {armcell([sv(n) for n in ARMS['ctl']], [st[n]['fault'] for n in ARMS['ctl']])} | "
              f"{sv('expert'):.1f} ({st['expert']['fault']}) |")
md += ['', '## other counts', '', '| | ' + ' | '.join(NAMES) + ' |', '|' + '---|' * (len(NAMES) + 1)]
for lab, fn in (('EVAL timeouts (all)', lambda n: sum(F[n][f]['timeout'] for f in FAM)), ('EVAL uns timeouts', lambda n: F[n]['uns']['timeout']),
                ('EVAL uns non-fault coll.', lambda n: F[n]['uns']['unavoid']), ('EVAL post-turn viol.', lambda n: F[n]['clo']['postturn_viol']),
                ('EVAL total at-fault', lambda n: T[n]['total_fault']), ('INT-2 uns timeouts', lambda n: res['int2']['uns'][n]['timeout']),
                ('INT-2 uns non-fault coll.', lambda n: res['int2']['uns'][n]['unavoid']), ('INT-2 uns stop viol. (red)', lambda n: res['int2']['uns'][n]['red'])) + tuple(
        (f'EVAL uns {k} ok/n (fault)', (lambda k: lambda n: f"{F[n]['uns']['by_' + k]['ok']}/{F[n]['uns']['by_' + k]['n']} ({F[n]['uns']['by_' + k]['fault']})")(k))
        for k in ('allway', 'minor_stop', 'unprot_left', 'priority')):
    md.append(f'| {lab} | ' + ' | '.join(str(fn(n)) for n in NAMES) + ' |')

for a in ('rl', 'ctl'):
    ns = ARMS[a]
    d1 = {f: round(float(np.mean([100 * F[n][f]['success'] for n in ns]) - 100 * F[R2][f]['success']), 2) for f in FAM}
    D1 = all(v >= -2.0 for v in d1.values())
    fr = float(np.mean([T[n]['total_fault_rate'] for n in ns])); D2 = fr <= T[R2]['total_fault_rate']
    pv = [F[n]['clo']['postturn_viol'] for n in ns]; D3 = max(pv) - min(pv) <= 2
    xe = sum(paired(E, R2, n, 'uns')[0] for n in ns); ye = sum(paired(E, R2, n, 'uns')[1] for n in ns); pe = mcn(xe, ye)
    xi = sum(paired(I, R2, n, 'uns')[0] for n in ns); yi = sum(paired(I, R2, n, 'uns')[1] for n in ns); pi = mcn(xi, yi)
    D4 = xe > ye and pe < 0.1 and xi > yi and pi < 0.1
    mc = {n: {f: dict(fail=paired(E, R2, n, f, 'fail'), fault=paired(E, R2, n, f), p_fail=round(mcn(*paired(E, R2, n, f, 'fail')), 4),
                      p_fault=round(mcn(*paired(E, R2, n, f)), 4)) for f in FAM} for n in ns}
    mci = {n: {lab: dict(fail=paired(I, R2, n, fam, 'fail', sl), fault=paired(I, R2, n, fam, 'fault', sl)) for lab, fam, sl in INT_ROWS} for n in ns}
    res['arms'][a] = dict(D1=D1, d1_pp=d1, D2=D2, fault_rate_mean=round(fr, 5), r2_fault_rate=T[R2]['total_fault_rate'], D3=D3, postturn=pv,
                          D4=D4, D4_evalr1=dict(r2_only=xe, arm_only=ye, p=round(pe, 4)), D4_int2=dict(r2_only=xi, arm_only=yi, p=round(pi, 4)),
                          passed_D1_D4=bool(D1 and D2 and D3 and D4), mcnemar_vs_r2_evalr1=mc, mcnemar_vs_r2_int2=mci)
    md += ['', f'## {a.upper()} rule check (vs r2_s4)', f'- D1 (every family ≥ r2_s4 − 2 pp): {"PASS" if D1 else "FAIL"} — worst {min(d1, key=d1.get)} {min(d1.values()):+.2f} pp',
           f'- D2 (mean at-fault {100 * fr:.2f} % ≤ r2_s4 {100 * T[R2]["total_fault_rate"]:.2f} %): {"PASS" if D2 else "FAIL"}',
           f'- D3 (post-turn viol. range {pv}): {"PASS" if D3 else "FAIL"}',
           f'- D4 (uns at-fault pooled, "r2_s4 only / {a} only"): INT-2 {xi}/{yi} p {pi:.4f}; EVAL-R1 {xe}/{ye} p {pe:.4f} -> {"PASS" if D4 else "FAIL"}',
           '', f'EVAL-R1 McNemar vs r2_s4 per seed (failures "r2_s4 only / {a} only" (p); at-fault):', '', '| family | ' + ' | '.join(ns) + ' |', '|' + '---|' * 4]
    for f in FAM:
        md.append(f'| {KO[f]} | ' + ' | '.join(f"{mc[n][f]['fail'][0]}/{mc[n][f]['fail'][1]} ({mc[n][f]['p_fail']:.3g}); fault {mc[n][f]['fault'][0]}/{mc[n][f]['fault'][1]}" for n in ns) + ' |')
    md += ['', f'INT-2 vs r2_s4 per seed (failures; at-fault, "r2_s4 only / {a} only"):', '', '| set | ' + ' | '.join(ns) + ' |', '|' + '---|' * 4]
    for lab, fam, sl in INT_ROWS:
        md.append(f'| {KO.get(lab, lab)} | ' + ' | '.join(f"{mci[n][lab]['fail'][0]}/{mci[n][lab]['fail'][1]} ({mcn(*mci[n][lab]['fail']):.3g}); fault {mci[n][lab]['fault'][0]}/{mci[n][lab]['fault'][1]} ({mcn(*mci[n][lab]['fault']):.3g})" for n in ns) + ' |')

# D5: RL vs control on INT-2 unsignalized at-fault, pooled over seed pairs k <-> k
x5 = sum(paired(I, r, c, 'uns')[0] for r, c in zip(ARMS['rl'], ARMS['ctl'])); y5 = sum(paired(I, r, c, 'uns')[1] for r, c in zip(ARMS['rl'], ARMS['ctl']))
p5 = mcn(x5, y5); D5 = y5 > x5 and p5 < 0.1
res['D5'] = dict(rl_only=x5, ctl_only=y5, p=round(p5, 4), passed=D5)
md += ['', '## D5 (RL vs control, INT-2 unsignalized at-fault, pooled over seed pairs k↔k)', f'- "RL only / control only" at-fault {x5}/{y5}, McNemar p {p5:.4f} -> {"PASS" if D5 else "FAIL"}']
# regression-to-the-mean view: arms vs the r2 siblings (reported, not in the rule)
md += ['', '## reported: unsignalized at-fault vs every r2 seed (pooled over the arm\'s 3 seeds, "r2_sX only / arm only" (p))', '']
res['vs_r2_seeds'] = {}
for a in ('rl', 'ctl'):
    cells = []
    for b in R2ALL:
        xe = sum(paired(E, b, n, 'uns')[0] for n in ARMS[a]); ye = sum(paired(E, b, n, 'uns')[1] for n in ARMS[a])
        xi = sum(paired(I, b, n, 'uns')[0] for n in ARMS[a]); yi = sum(paired(I, b, n, 'uns')[1] for n in ARMS[a])
        res['vs_r2_seeds'][f'{a}_vs_{b}'] = dict(evalr1=[xe, ye, round(mcn(xe, ye), 4)], int2=[xi, yi, round(mcn(xi, yi), 4)])
        cells.append(f'{b}: EVAL-R1 {xe}/{ye} ({mcn(xe, ye):.3g}), INT-2 {xi}/{yi} ({mcn(xi, yi):.3g})')
    md.append(f'- {a.upper()}: ' + '; '.join(cells))
md += ['', '## RL vs control per family (seed k ↔ k pooled): failures "RL only / control only" (p)', '']
rc = {}
for f in FAM:
    x = sum(paired(E, r, c, f, 'fail')[0] for r, c in zip(ARMS['rl'], ARMS['ctl'])); y = sum(paired(E, r, c, f, 'fail')[1] for r, c in zip(ARMS['rl'], ARMS['ctl']))
    rc[f] = dict(rl_only=x, ctl_only=y, p=round(mcn(x, y), 4)); md.append(f'- EVAL-R1 {KO[f]}: {x}/{y} (p {mcn(x, y):.3g})')
for lab, fam, sl in INT_ROWS:
    x = sum(paired(I, r, c, fam, 'fail', sl)[0] for r, c in zip(ARMS['rl'], ARMS['ctl'])); y = sum(paired(I, r, c, fam, 'fail', sl)[1] for r, c in zip(ARMS['rl'], ARMS['ctl']))
    rc['int2_' + lab] = dict(rl_only=x, ctl_only=y, p=round(mcn(x, y), 4)); md.append(f'- INT-2 {KO.get(lab, lab)}: {x}/{y} (p {mcn(x, y):.3g})')
res['rl_vs_ctl'] = rc
adopt = None
rl_pass = res['arms']['rl']['passed_D1_D4'] and D5
if rl_pass:
    ok = [n for n in ARMS['rl'] if all(100 * (F[n][f]['success'] - F[R2][f]['success']) >= -2.0 for f in FAM) and T[n]['total_fault_rate'] <= T[R2]['total_fault_rate']]
    if ok:
        adopt = sorted(ok, key=lambda n: (-T[n]['summary_score'], T[n]['total_fault']))[0]
        shutil.copy(f'data/{adopt}.pt', 'data/student_rl2.pt')
        res['sha256'] = hashlib.sha256(open('data/student_rl2.pt', 'rb').read()).hexdigest()
res['rl_passed_D1_D5'] = bool(rl_pass); res['adopted'] = adopt
res['ctl_candidate'] = bool(res['arms']['ctl']['passed_D1_D4']) and not rl_pass
res['decision'] = (f'ADOPT {adopt} -> data/student_rl2.pt (rl2)' if adopt else
                   ('NO ADOPTION: r2 stays official' + ('; CONTROL passes D1-D4 -> candidate only (no D5)' if res['ctl_candidate'] else '')))
md += ['', f"## Decision: {res['decision']}"]
json.dump(res, open('data/eval_s/decision_rl2.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
open('logs/table_rl2.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('\n'.join(md))
