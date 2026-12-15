"""Gate: new model vs reference on the same seeds. python gate.py NEW.json REF_SCEN.json REF_NIGHT.json TARGET_FAM
Rules (coordinator cyc3_plan): target family success improves; every other scen family drops <= 3 episodes;
fixed small suites (orig tee skew narrow double curve) <= 1 at-fault collision each; persbig at-fault <= 2.2 %."""
import json, sys
new, rs, rn, tgt = sys.argv[1:5]
N = json.load(open(new, encoding='utf-8'))['sets']; S = json.load(open(rs, encoding='utf-8'))['sets']; R = json.load(open(rn, encoding='utf-8'))['sets']
ok = True; rows = []
for f in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch'):
    k = f'scen_{f}_test'; a, b = N[k]['summary'], S[k]['summary']
    na, nb = round(a['success'] * a['n']), round(b['success'] * b['n']); d = na - nb
    good = d > 0 if f == tgt else d >= -3; ok &= good
    rows.append(f"{f}: {nb}->{na} /{a['n']} ({d:+d}) fault {round(b['coll_fault']*b['n'])}->{round(a['coll_fault']*a['n'])} {'' if good else 'FAIL'}"
                + (f" turnaround {b.get('turnaround')}->{a.get('turnaround')}" if f == 'clo' else '') + (f" under {b.get('fail_under')}->{a.get('fail_under')}" if f == 'obs' else ''))
for k in ('orig', 'tee', 'skew', 'narrow', 'double', 'curve', 'pers', 'persbig'):
    if k not in N: rows.append(f'{k}: missing'); ok = False; continue
    a, b = N[k]['summary'], R[k]['summary']; fa = round(a['coll_fault'] * a['n'])
    good = True if k == 'pers' else (a['coll_fault'] <= 0.022 if k == 'persbig' else fa <= 1); ok &= good
    rows.append(f"{k}: success {b['success']:.3f}->{a['success']:.3f} fault {round(b['coll_fault']*b['n'])}->{fa} /{a['n']} {'' if good else 'FAIL'}")
print('\n'.join(rows)); print('GATE', 'PASS' if ok else 'FAIL')
