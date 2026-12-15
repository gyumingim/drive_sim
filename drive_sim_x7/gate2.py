"""Extended gate (cyc4_diag): python gate2.py TARGET NEW.json[,more.json] REF.json[,more.json]
(later files in a comma list override earlier ones set by set).
 - target family success improves (uns: on 100 seeds = dev 900050..099 + 900000..049), others drop <= 3 episodes
   (uns always judged on the 100 seeds);
 - uns stop-sign violations (100 seeds) <= reference; clo at-fault <= reference + 1;
 - fixed small suites (orig tee skew narrow double curve) <= 1 at-fault each; persbig at-fault <= 2.2 %."""
import json, sys
def load(lst):
    S = {}
    for f in lst.split(','):
        S.update(json.load(open(f, encoding='utf-8'))['sets'])
    return S
tgt, N, R = sys.argv[1], load(sys.argv[2]), load(sys.argv[3])
cnt = lambda s, k: round(s['summary'][k] * s['summary']['n'])
ok = True; rows = []
for f in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch'):
    ks = [f'scen_{f}_test'] + ([f'scen_{f}'] if f == 'uns' else [])
    miss = [k for k in ks if k not in N or k not in R]
    if miss: rows.append(f'{f}: missing {miss} FAIL'); ok = False; continue
    na = sum(cnt(N[k], 'success') for k in ks); nb = sum(cnt(R[k], 'success') for k in ks); n = sum(N[k]['summary']['n'] for k in ks); d = na - nb
    good = d > 0 if f == tgt else d >= -3
    extra = ''
    if f == 'uns':
        ra, rb = sum(cnt(N[k], 'red') for k in ks), sum(cnt(R[k], 'red') for k in ks); good &= ra <= rb; extra = f' stop-viol {rb}->{ra}'
        ta, tb = sum(cnt(N[k], 'timeout') for k in ks), sum(cnt(R[k], 'timeout') for k in ks); extra += f' timeout {tb}->{ta}'
    if f == 'clo':
        fa, fb = cnt(N[ks[0]], 'coll_fault'), cnt(R[ks[0]], 'coll_fault'); good &= fa <= fb + 1
        extra = f" turnaround {R[ks[0]]['summary'].get('turnaround')}->{N[ks[0]]['summary'].get('turnaround')}"
    if f == 'obs':
        extra = f" under {R[ks[0]]['summary'].get('fail_under')}->{N[ks[0]]['summary'].get('fail_under')}"
    ok &= good
    rows.append(f"{f}: {nb}->{na} /{n} ({d:+d}) fault {sum(cnt(R[k], 'coll_fault') for k in ks)}->{sum(cnt(N[k], 'coll_fault') for k in ks)}{extra} {'' if good else 'FAIL'}")
for k in ('orig', 'tee', 'skew', 'narrow', 'double', 'curve', 'pers', 'persbig'):
    if k not in N or k not in R: rows.append(f'{k}: missing FAIL'); ok = False; continue
    a, b = N[k]['summary'], R[k]['summary']; fa = round(a['coll_fault'] * a['n'])
    good = True if k == 'pers' else (a['coll_fault'] <= 0.022 if k == 'persbig' else fa <= 1); ok &= good
    rows.append(f"{k}: success {b['success']:.3f}->{a['success']:.3f} fault {round(b['coll_fault']*b['n'])}->{fa} /{a['n']} {'' if good else 'FAIL'}")
print('\n'.join(rows)); print('GATE', 'PASS' if ok else 'FAIL')
