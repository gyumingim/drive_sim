"""cyc15 gate (decisions.md 04:48, rule 4): python gate15.py -> data/eval_s/gate15.json + logs/gate_table15.md (+ copies the adopted ckpt to data/student_s12.pt)
Reference s11 (= c14f_s0) on the gate seeds. Arm conditions R1-R3 (H vs F, post-turn violations), checkpoint conditions C1-C4 per H checkpoint."""
import json, os, shutil, time
from math import comb
E = 'data/eval_s/'
SL = ['rot', 'uns', 'uns_aw', 'obs', 'clo', 'aly', 'sch']
F = {0: 's11', 1: 'c14f_s1', 2: 'c14f_s2', 3: 'c15f_s3'}
H = {i: f'c15h_s{i}' for i in range(5)}


def mcn(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def load(n):
    f = f'{E}{n}_gate.json'
    if not os.path.exists(f):
        return None
    d = json.load(open(f, encoding='utf-8'))
    return d, {sl: {r['seed']: r for r in d['sets'][sl]['per_seed']} for sl in SL}


def nf(A, sls):
    return sum(A[sl][s]['out'] == 'fault' for sl in sls for s in A[sl])


def row(n, L):
    d, A = L; c = d['sets']['clo']['summary']
    return dict(name=n, ckpt=d['ckpt'], created=d['created'], viol=c['postturn_viol'], turn_ok=c['turnaround_ok'], turn_n=c['turnaround_n'],
                fam={sl: dict(ok=d['sets'][sl]['summary']['ok'], n=d['sets'][sl]['summary']['n'], fault=d['sets'][sl]['summary']['fault']) for sl in SL},
                fault=nf(A, SL), gate_sum=sum(d['sets'][sl]['summary']['ok'] for sl in SL))


LR = load('s11'); assert LR, 's11 gate missing'
ref = row('s11', LR); R = LR[1]
L10 = load('s10'); s10 = row('s10', L10) if L10 else None
Fr = {i: row(n, l) for i, n in F.items() if (l := load(n))}
Hr = {i: row(n, l) for i, n in H.items() if (l := load(n))}
res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ref='s11', rules='decisions.md 04:48 rule 4', s10=s10, s11=ref, F=Fr, H=Hr,
           inputs={r['name']: dict(file=f"{E}{r['name']}_gate.json", created=r['created'], ckpt=r['ckpt']) for r in [ref] + list(Fr.values()) + list(Hr.values()) + ([s10] if s10 else [])})
hv = [r['viol'] for r in Hr.values()]
nH = len(Hr)
R1 = bool(hv) and max(hv) <= 5
R2 = (sum(v <= 2 for v in hv) >= 4) if nH == 5 else (nH == 4 and all(v <= 2 for v in hv))
pair = [i for i in range(4) if i in Hr and i in Fr]
R3 = bool(pair) and sum(Hr[i]['viol'] for i in pair) <= sum(Fr[i]['viol'] for i in pair)
res['arm'] = dict(R1=R1, R2=R2, R3=R3, H_viol=hv, n_H=nH, paired=pair, H_pair_sum=sum(Hr[i]['viol'] for i in pair), F_pair_sum=sum(Fr[i]['viol'] for i in pair),
                  PASS=bool(R1 and R2 and R3))
res['ckpt'] = {}
for i, r in Hr.items():
    A = load(r['name'])[1]
    c1 = r['viol'] <= ref['viol'] + 1; c2 = r['turn_ok'] >= ref['turn_ok'] - 2
    c3_by = {sl: r['fam'][sl]['ok'] / r['fam'][sl]['n'] * 100 >= ref['fam'][sl]['ok'] / ref['fam'][sl]['n'] * 100 - 3 for sl in SL}
    c4 = r['fault'] <= ref['fault'] + 3
    x = y = 0
    for sl in SL:
        for s in A[sl]:
            fa, fr = A[sl][s]['out'] == 'fault', R[sl][s]['out'] == 'fault'; x += fa and not fr; y += fr and not fa
    res['ckpt'][r['name']] = dict(C1=c1, C2=c2, C3=all(c3_by.values()), C3_by=c3_by, C4=c4, fault_vs_s11=dict(only_cand=x, only_s11=y, p=round(mcn(x, y), 4)),
                                  PASS=bool(c1 and c2 and all(c3_by.values()) and c4))
P = [n for n, v in res['ckpt'].items() if v['PASS']] if res['arm']['PASS'] else []
res['passing'] = P
by = {r['name']: r for r in Hr.values()}
res['adopt'] = sorted(P, key=lambda n: (-by[n]['gate_sum'], by[n]['fault']))[0] if P else None
if res['adopt']:
    shutil.copyfile(by[res['adopt']]['ckpt'], 'data/student_s12.pt'); res['adopted_file'] = 'data/student_s12.pt'
json.dump(res, open(f'{E}gate15.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
yn = lambda b: 'ok' if b else 'FAIL'
T = ['# cyc15 gate (seeds uns 9,800,000–299 + all-way 9,810,000–099; rot/obs/aly/sch 9,820,000–099; clo 9,820,000–199). ok (at-fault)', f'created {res["created"]}', '',
     '| model | ' + ' | '.join(SL) + ' | turnaround ok/n | post-turn viol | at-fault total | gate sum | C1 | C2 | C3 | C4 | PASS |', '|' + '---|' * 17]
def line(r, tail):
    return f"| {r['name']} | " + ' | '.join(f"{r['fam'][sl]['ok']} ({r['fam'][sl]['fault']})" for sl in SL) + f" | {r['turn_ok']}/{r['turn_n']} | {r['viol']} | {r['fault']} | {r['gate_sum']} | {tail} |"
if s10: T.append(line(s10, ' | | | | ref-old'))
T.append(line(ref, ' | | | | ref'))
for i, r in Fr.items():
    if r['name'] != 's11': T.append(line(r, ' | | | | F control'))
for i, r in Hr.items():
    v = res['ckpt'][r['name']]; T.append(line(r, f"{yn(v['C1'])} | {yn(v['C2'])} | {yn(v['C3'])} | {yn(v['C4'])} | {'PASS' if v['PASS'] else 'fail'}"))
a = res['arm']
T += ['', f"Arm: R1 max H viol {max(hv) if hv else '-'} <= 5: {yn(R1)} ; R2 H seeds with viol <= 2: {sum(v <= 2 for v in hv)}/{nH}: {yn(R2)} ; "
          f"R3 paired s{pair}: H {a['H_pair_sum']} <= F {a['F_pair_sum']}: {yn(R3)} -> ARM {'PASS' if a['PASS'] else 'FAIL'}",
      f"passing checkpoints: {P or 'none'} -> adopt: {res['adopt'] or 'none (s11 stays)'}"]
open('logs/gate_table15.md', 'w', encoding='utf-8').write('\n'.join(T) + '\n'); print('\n'.join(T))
