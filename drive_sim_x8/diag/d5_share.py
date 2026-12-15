"""Expected loss share of turn-around samples in the LAST training run of s2 / s4 (same formula as train_s.py, val episodes
excluded). python diag/d5_share.py -> diag/d5_share.json. Only light fields are loaded."""
import json, time, os, sys
import numpy as np
X, X5, R = '../drive_sim_x/data/', '../drive_sim_x5/data/', '../drive_sim/data/'
OLD = [R + 'r4_d0.npz', R + 'r4_d1.npz', R + 'r4_d2.npz', X + 's1_d0.npz', X + 's1_d1.npz', X + 's1_d2.npz', X + 's2_d0.npz', X + 's2_d1.npz', X + 's2_d2.npz']
RUNS = {'s2 (iter2)': dict(files=OLD, man_w=8, borrow=6, drop_old_man=0, drop_obs=0, recent=1),
        's4 (iter2)': dict(files=OLD + [X + 's3_d0.npz', X + 's3_d1.npz', X + 's3_d2.npz', X5 + 's4_d0.npz', X5 + 's4_d1.npz', X5 + 's4_d2.npz'],
                           man_w=8, borrow=6, drop_old_man=12, drop_obs=9, recent=1)}
FAMS = ['rot', 'uns', 'obs', 'clo', 'aly', 'sch']
cache = {}


def light(f):
    if f not in cache:
        p = np.load(f); n = len(p['wps'])
        new = 'man' in p.files
        cache[f] = dict(wps=p['wps'], v=p['ego'][:, 3], ep=p['episode'], src=p['src'] if new else np.full(n, -1, np.int8),
                        man=p['man'] if new else np.zeros(n, np.int8), cmd=p['cmd'])
    return cache[f]


out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), runs={})
for name, c in RUNS.items():
    L = [light(f) for f in c['files']]
    cat = lambda k: np.concatenate([x[k] for x in L])
    fi = np.concatenate([np.full(len(x['wps']), i) for i, x in enumerate(L)])
    wps, v, ep, src, man, cmd = cat('wps'), cat('v'), cat('ep'), cat('src'), cat('man'), cat('cmd')
    pl = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(wps), 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    sm = (np.abs(v) < 0.5) & (pl > 3.0); turn = (man > 0) | (cmd == 3)
    borrow = (src == 2) & (np.abs(wps[:, :, 1]).max(1) > 1.0)
    w = np.where(sm, 5.0, 1.0) * np.where(turn, c['man_w'], 1.0) * np.where(borrow, c['borrow'], 1.0)
    if c['drop_old_man']:
        w[(man > 0) & (fi < c['drop_old_man'])] = 0
    if c['drop_obs']:
        w[(src == 2) & (fi < c['drop_obs'])] = 0
    tr = (ep % 20) != 0
    new = fi >= len(L) - c['recent']
    pr = np.where(tr, 0.5 / tr.sum(), 0) + np.where(tr & new, 0.5 / (tr & new).sum(), 0)
    wl = pr * w; W = wl.sum()
    sh = {('map' if k < 0 else FAMS[k]): round(100 * float(wl[src == k].sum() / W), 1) for k in range(-1, 6)}
    sh['turn-around man'] = round(100 * float(wl[man > 0].sum() / W), 1); sh['turn-around approach (cmd=3, not man)'] = round(100 * float(wl[(cmd == 3) & (man == 0)].sum() / W), 1)
    sh['man samples with weight > 0'] = int(((man > 0) & (w > 0) & tr).sum())
    out['runs'][name] = sh; print(name, json.dumps(sh), flush=True)
json.dump(out, open('diag/d5_share.json', 'w'), indent=1)
