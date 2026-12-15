import json, sys, numpy as np
sys.path.insert(0, '.')
import scen
# (a) expert label at the moment of the curb hit (held clo, student driving)
res = json.load(open('diag/clo50_held_s1.json')); n = 0; fwd = 0; lens = []
for r in res:
    if r['rer'] == 'turn' and r['tr'] and not r['ok']:
        last = r['tr'][-5:]; n += 1; fwd += all(t[5] == 1 for t in last); lens.append(len(r['tr']))
print('held clo turn fails:', n, '| expert label still "forward" during the last 0.5 s before the curb hit:', fwd, '| n_obj seen', sorted(set(r['n_obj'] for r in res)))
ex = json.load(open('diag/clo50_held_expert.json'))
first = [next(i for i, t in enumerate(r['tr']) if t[0] >= 1) for r in ex if r['tr']]
print('expert: steps in first forward arc before the first cusp (held):', np.median(first), ' student man steps before hit: median', np.median(lens))
ext = json.load(open('diag/clo50_train_expert.json'))
first = [next(i for i, t in enumerate(r['tr']) if t[0] >= 1) for r in ext if r['tr']]
print('expert first-arc steps (train params): median', np.median(first), 'min', min(first), '| segments: held', sorted(set(r['tr'][-1][7] for r in ex if r['tr'])), 'train', sorted(set(r['tr'][-1][7] for r in ext if r['tr'])))
# (b) route mask during bypass
for held, seed in [(True, 900050), (False, 8100000), (False, 8100003)]:
    mp = scen.build_obs(seed, held=held); lp, lt, lm = scen.lane_chunks_s(mp)
    z = mp.paths[1].zones[0]; nom = mp.paths[0]
    print('obs', 'held' if held else 'train', mp.params, 'chunks', len(lp), 'bypass zone s', round(z['s0'] + 1, 1), '-', round(z['s1'], 1))
    for c in range(len(lp)):
        s0, _ = nom.project(lp[c, 0]); s1, _ = nom.project(lp[c, -1])
        if lm[0, c] != lm[1, c] or (lt[c] != 0 and min(s0, s1) < z['s1'] and max(s0, s1) > z['s0']):
            print(f'    chunk {c} type {lt[c]} s {min(s0,s1):.0f}-{max(s0,s1):.0f}: on-route nominal {int(lm[0,c])} bypass {int(lm[1,c])}')
# (c) data share
import numpy as np
tot = 0; rows = []
for f, n_old in [('r4 d0-d2', 569672 + 255531 + 276968)]:
    tot += n_old
for f in ['data/s1_d0.npz', 'data/s1_d1.npz', 'data/s1_d2.npz']:
    p = np.load(f); src = p['src']; wps = p['wps']; n = len(src); tot += n
    lb = (src == 2) & (np.abs(wps[:, :, 1]).max(1) > 1); rev = (p['man'] > 0) & (wps[:, 0, 0] < -0.02)
    rows.append((f, n, int((src == 2).sum()), int(lb.sum()), int((src == 3).sum()), int(p['man'].sum()), int(rev.sum())))
print('file, n, obs, obs lane-borrow(label |y|>1m), clo, man, man-with-reverse-label'); [print('  ', r) for r in rows]
a = np.array([r[1:] for r in rows]).sum(0)
print('final training set total', tot, '| obs %.2f%% lane-borrow %.2f%% man %.2f%% reverse-label %.2f%%' % tuple(100 * a[i] / tot for i in (1, 2, 4, 5)))
print('sample draws: iter0 6000*512 = %.2f epochs of 1.53M; iter1 2000*512 = %.2f epochs of %.2fM; iter2 = %.2f epochs of %.2fM' % (6000*512/1529084, 2000*512/(0.95*(1102171+504757+236854)), (1102171+504757+236854)/1e6, 2000*512/(0.95*tot), tot/1e6))
