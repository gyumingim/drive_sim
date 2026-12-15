"""cyc9 gate = gate2 rules (x8, unchanged thresholds) with ONE change written before any cyc9 gate result (decisions.md):
clo is judged on dev 900050..099 (50) + dev extension 905000..905149 (150) = 200 clo episodes (~90 turnarounds) instead of 50 (~21).
python gate3.py TARGET NEW_NAME REF_NAME [NIGHT_NEW.json] [NIGHT_REF.json]
  reads data/eval_s/<NAME>.json (scen dev + uns), data/eval_s/<NAME>_ext.json (clo ext); night sets from NAME.json or the given files.
Rules: target family success improves, others drop <= 3; uns stop-viol <= ref (100 seeds); clo at-fault (incl. static barrier/curb
contacts, fixed scoring) <= ref + 1 on the 200 clo episodes; fixed suites <= 1 at-fault each; persbig at-fault <= 2.2 %."""
import json, sys
E = 'data/eval_s/'
def L(f): return json.load(open(f, encoding='utf-8'))['sets']
tgt, nn, rn = sys.argv[1], sys.argv[2], sys.argv[3]
N, R = L(E + nn + '.json'), L(E + rn + '.json')
if len(sys.argv) > 4: N.update({k: v for k, v in L(sys.argv[4]).items() if k not in ('scen_rot_test','scen_uns_test','scen_obs_test','scen_clo_test','scen_aly_test','scen_sch_test','scen_uns')})
if len(sys.argv) > 5: R.update({k: v for k, v in L(sys.argv[5]).items() if k not in ('scen_rot_test','scen_uns_test','scen_obs_test','scen_clo_test','scen_aly_test','scen_sch_test','scen_uns')})
NX, RX = L(E + nn + '_ext.json'), L(E + rn + '_ext.json')
rows = lambda S, k: S[k]['per_seed']
ok = True; out = []
for f in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch'):
    if f == 'clo':
        a = rows(N, 'scen_clo_test') + rows(NX, 'scen_clo_test'); b = rows(R, 'scen_clo_test') + rows(RX, 'scen_clo_test')
    else:
        ks = [f'scen_{f}_test'] + (['scen_uns'] if f == 'uns' else [])
        a = sum((rows(N, k) for k in ks), []); b = sum((rows(R, k) for k in ks), [])
    assert [r['seed'] for r in a] == [r['seed'] for r in b], f
    sa = sum(r['out'] == 'ok' for r in a); sb = sum(r['out'] == 'ok' for r in b); d = sa - sb
    fa = sum(r['out'] == 'fault' for r in a); fb = sum(r['out'] == 'fault' for r in b)
    good = d > 0 if f == tgt else d >= -3
    ex = ''
    if f == 'uns':
        ra = sum(r['out'] == 'red' for r in a); rb = sum(r['out'] == 'red' for r in b); good &= ra <= rb; ex = f' stop-viol {rb}->{ra}'
    if f == 'clo':
        good &= fa <= fb + 1
        ta = [r for r in a if (r['det'] or {}).get('kind') == 'turnaround']; tb = [r for r in b if (r['det'] or {}).get('kind') == 'turnaround']
        ca = sum(r['m'].get('collision_obj', 0) > 0 for r in a); cb = sum(r['m'].get('collision_obj', 0) > 0 for r in b)
        rda = sum(r['out'] == 'red' for r in ta); rdb = sum(r['out'] == 'red' for r in tb)
        ex = (f" turnaround {sum(r['out'] == 'ok' for r in tb)}/{len(tb)}->{sum(r['out'] == 'ok' for r in ta)}/{len(ta)}"
              f" barrier/curb contacts {cb}->{ca} post-turn stop-viol {rdb}->{rda}")
    ok &= good
    out.append(f"{f}: {sb}->{sa} /{len(a)} ({d:+d}) fault {fb}->{fa}{ex} {'' if good else 'FAIL'}")
for k in ('orig', 'tee', 'skew', 'narrow', 'double', 'curve', 'pers', 'persbig'):
    if k not in N or k not in R: out.append(f'{k}: missing FAIL'); ok = False; continue
    a, b = N[k]['summary'], R[k]['summary']; fa = round(a['coll_fault'] * a['n'])
    good = True if k == 'pers' else (a['coll_fault'] <= 0.022 if k == 'persbig' else fa <= 1); ok &= good
    out.append(f"{k}: success {b['success']:.3f}->{a['success']:.3f} fault {round(b['coll_fault']*b['n'])}->{fa} /{a['n']} {'' if good else 'FAIL'}")
print('\n'.join(out)); print('GATE', 'PASS' if ok else 'FAIL')
