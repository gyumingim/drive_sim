"""cyc13: does 'seconds stopped' carry the all-way turn-order information? On all-way decision frames (same selection as c13_phase0, sdone=1)
indicator I = some perceived (I2: same but the car within 16 m of the junction centre = at another stop line) stopped car within 30 m has stopped longer than the ego (age > ego age + 0.2 s). Report P(expert hold | I), P(hold | not I).
python diag/c13_infocheck.py OUT.json FILE..."""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np
import scen, train_s, stopage
train_s.LABEL_KEY = 'wps_fix11'; train_s.SA = True
res = {}
for f in sys.argv[2:]:
    d = train_s.load(f); ep = d['episode']
    keep = (d['src'] == 1) & (d['man'] == 0) & (d['cmd'] != 3) & (d['stopd'] > -6) & (d['stopd'] < 4) & (np.abs(d['ego'][:, 3]) < 3) & (d['sdone'] > 0.5)
    aw = np.zeros(len(ep), bool)
    for e in np.unique(ep[keep]):
        if scen.build_uns(int(e), held=False).params['ctrl'] == 'allstop':
            aw[ep == e] = True
    w = d['wps']; pl = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(w), 1, 2), np.float32), w], 1), axis=1), axis=-1).sum(-1)
    m = keep & aw & ((pl < 0.5) | (pl > 1.5)); hold = pl < 0.5
    dist = np.hypot(d['cars'][..., 0] - d['ego'][:, None, 0], d['cars'][..., 1] - d['ego'][:, None, 1])
    ca = d['sa_car'].astype(np.float32) * 10; ea = d['sa_ego'].astype(np.float32) * 10
    I = ((d['car_m'] > 0) & (dist < 30) & (np.abs(d['cars'][..., 3]) < 0.25) & (ca > ea[:, None] + 0.2)).any(1)
    rc = np.hypot(d['cars'][..., 0], d['cars'][..., 1])   # uns junction centre is the origin
    I2 = ((d['car_m'] > 0) & (rc < 16) & (np.abs(d['cars'][..., 3]) < 0.25) & (ca > ea[:, None] + 0.2)).any(1)
    mv = ((d['car_m'] > 0) & (dist < 20) & (np.abs(d['cars'][..., 3]) > 0.5)).any(1)
    r = dict(n=int(m.sum()), n_I=int((m & I).sum()), hold_given_I=round(float(hold[m & I].mean()) * 100, 1) if (m & I).any() else None,
             hold_given_notI=round(float(hold[m & ~I].mean()) * 100, 1) if (m & ~I).any() else None,
             hold_given_notI_nomover=round(float(hold[m & ~I & ~mv].mean()) * 100, 1) if (m & ~I & ~mv).any() else None,
             n_notI_nomover=int((m & ~I & ~mv).sum()),
             atline_n_I2=int((m & I2).sum()), hold_given_I2=round(float(hold[m & I2].mean()) * 100, 1) if (m & I2).any() else None,
             hold_given_notI2=round(float(hold[m & ~I2].mean()) * 100, 1) if (m & ~I2).any() else None,
             hold_given_notI2_nomover=round(float(hold[m & ~I2 & ~mv].mean()) * 100, 1) if (m & ~I2 & ~mv).any() else None, n_notI2_nomover=int((m & ~I2 & ~mv).sum()),
             hold_given_I2_nomover=round(float(hold[m & I2 & ~mv].mean()) * 100, 1) if (m & I2 & ~mv).any() else None, n_I2_nomover=int((m & I2 & ~mv).sum()))
    res[f] = r; print(f, r, flush=True)
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=sys.argv[2:], res=res), open(sys.argv[1], 'w'), indent=1)
