"""cycle-6 diag: (a) hold-vs-go label mix at the stop line in expert uns data (is 'stop done' observable?), (b) where rotary faults happen.
Run from drive_sim_x/."""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, json, scen
for f in ('data/s3_d0.npz', 'data/s3_d2.npz'):
    p = np.load(f); src = p['src']; m = src == 1
    ego = p['ego'][m]; sd = p['stopd'][m]; wps = p['wps'][m]
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(wps), 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    near = (sd > -1.0) & (sd < 3.0); still = np.abs(ego[:, 3]) < 0.25
    a = near & still
    print(f, 'uns samples', int(m.sum()), 'at line & |v|<0.25:', int(a.sum()), 'label hold(<0.5m)', int((plen[a] < 0.5).sum()), 'creep(0.5-3)', int(((plen[a] >= 0.5) & (plen[a] <= 3)).sum()), 'go(>3m, x5 weight)', int((plen[a] > 3).sum()))
    b = near & (np.abs(ego[:, 3]) >= 0.25) & (np.abs(ego[:, 3]) < 0.6)
    print('   at line & 0.25<=|v|<0.6:', int(b.sum()), 'hold', int((plen[b] < 0.5).sum()), 'go', int((plen[b] > 3).sum()))
for sd_, nm in ((900051, 's2'), (900078, 's2'), (900085, 's2'), (900097, 's2'), (900064, 's3'), (900089, 's3'), (900095, 's3')):
    mp = scen.BUILDERS['rot'](sd_, held=True); r = mp.paths[mp.ego['route']]
    print('rot', sd_, nm, 'zones', [(round(z['line'], 1), round(z.get('s1', -1), 1), [k for k in z if k in ('stop', 'fcfs', 'yield', 'peek', 'vis')]) for z in r.zones], 'marks', {k: (round(float(v), 1) if isinstance(v, (int, float)) else '..') for k, v in r.marks.items()}, 'goal', round(r.s_goal, 1), 's0', round(mp.ego['s0'], 1))
