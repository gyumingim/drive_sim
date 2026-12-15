"""cyc12: how many 'gap decision' frames are in the training data?  python diag/c12_data.py OUT.json FILE...
uns samples (src 1) and clo post-turn return samples (src 3, man 0, cmd != 3, inside a stop zone) inside the decision window
(-6 < stopd < 4 m = from 4 m before the line to the commit point) with sdone=1 (already stopped) or no stop zone (stopd window but
priority/left-turn yield) and |v| < 3: label hold (plan < 0.5 m) / creep (0.5-1.5) / go (> 1.5); with >= 1 perceived car within 40 m."""
import sys, json, time
import numpy as np
out = {}
for f in sys.argv[2:]:
    p = np.load(f)
    src, stopd, sd, ego, cmd, man = p['src'], p['stopd'], p['sdone'], p['ego'], p['cmd'], p['man']
    wps = p['wps']
    pl = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(wps), 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    cars, cm = p['cars'], p['car_m']
    dmin = np.where(cm > 0, np.hypot(cars[..., 0], cars[..., 1]), 1e9).min(1)   # ego-frame? (if world frame, see note)
    eg = ego[:, :2]
    dmin_w = np.where(cm > 0, np.hypot(cars[..., 0] - eg[:, None, 0], cars[..., 1] - eg[:, None, 1]), 1e9).min(1)
    v = np.abs(ego[:, 3])
    win = (stopd > -6) & (stopd < 4) & (v < 3) & (man == 0) & (cmd != 3)
    row = {}
    for nm, k in (('uns', 1), ('clo', 3)):
        m0 = (src == k)
        m = m0 & win & ((sd > 0.5) | (nm == 'uns'))
        near = m & (np.minimum(dmin, dmin_w) < 40)
        row[nm] = dict(samples=int(m0.sum()), episodes=int(len(np.unique(p['episode'][m0]))), window=int(m.sum()),
                       window_sdone1=int((m & (sd > 0.5)).sum()), window_car40=int(near.sum()),
                       hold=int((m & (pl < 0.5)).sum()), creep=int((m & (pl >= 0.5) & (pl < 1.5)).sum()), go=int((m & (pl >= 1.5)).sum()),
                       car40_hold=int((near & (pl < 0.5)).sum()), car40_go=int((near & (pl >= 1.5)).sum()))
    row['total'] = int(len(src)); out[f] = row; print(f, json.dumps(row), flush=True)
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), files=sys.argv[2:], counts=out), open(sys.argv[1], 'w'), indent=1)
