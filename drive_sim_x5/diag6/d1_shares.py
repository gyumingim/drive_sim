"""cycle-6 diag: effective loss-weight share per family in each training iteration of s2 and s3 (read-only)."""
import numpy as np, sys, json
X = '../../drive_sim_x/data/'; R = '../../drive_sim/data/'
FILES = [R+'r4_d0.npz', R+'r4_d1.npz', R+'r4_d2.npz'] + [X+f'{s}_d{i}.npz' for s in ('s1', 's2', 's3') for i in range(3)]
FAM = ['map', 'rot', 'uns', 'obs', 'clo', 'aly', 'sch']
D = []
for f in FILES:
    p = np.load(f); n = len(p['wps']); new = 'obj_m' in p.files
    wps = p['wps']; ego = p['ego']; ep = p['episode']
    src = p['src'].astype(int) if new else np.full(n, -1); man = p['man'] if new else np.zeros(n, np.int8); cmd = p['cmd']
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    sm = (np.abs(ego[:, 3]) < 0.5) & (plen > 3.0); turn = (man > 0) | (cmd == 3); borrow = (src == 2) & (np.abs(wps[:, :, 1]).max(1) > 1.0)
    w = np.where(sm, 5.0, 1.0) * np.where(turn, 8.0, 1.0) * np.where(borrow, 6.0, 1.0)
    tr = (ep % 20) != 0
    D.append(dict(src=src[tr], w=w[tr], turn=turn[tr], sm=sm[tr])); print('loaded', f, n, flush=True)
def shares(nfiles, drop_obs_before):
    out = {}
    ws = []
    for i in range(nfiles):
        w = D[i]['w'].copy()
        if drop_obs_before: w[(D[i]['src'] == 2)] *= (0.0 if i < drop_obs_before else 1.0)
        ws.append(w)
    n_all = sum(len(w) for w in ws); n_new = len(ws[-1])
    # per-sample draw prob: 0.5 uniform over all + 0.5 uniform over the newest file
    tot = {}
    for i in range(nfiles):
        pr = 0.5 / n_all + (0.5 / n_new if i == nfiles - 1 else 0.0)
        for k in range(-1, 6):
            m = D[i]['src'] == k
            tot[k] = tot.get(k, np.zeros(4)) + np.array([pr * ws[i][m].sum(), pr * m.sum(), pr * (ws[i][m] * D[i]['turn'][m]).sum(), pr * (ws[i][m] * D[i]['sm'][m]).sum()])
    W = sum(v[0] for v in tot.values())
    return {FAM[k + 1]: dict(loss=round(100 * v[0] / W, 1), samples=round(100 * v[1], 1)) for k, v in tot.items()}, round(100 * sum(v[2] for v in tot.values()) / W, 1)
res = {}
for name, nf, dr in [('s2_iter0', 7, 0), ('s2_iter1', 8, 0), ('s2_iter2', 9, 0), ('s3_iter0', 10, 9), ('s3_iter1', 11, 9), ('s3_iter2', 12, 9)]:
    sh, turn = shares(nf, dr); res[name] = dict(fam=sh, turn_loss_share=turn)
    print(name, 'loss% ', {k: v['loss'] for k, v in sh.items()}, 'turn-around loss%', turn)
    print(' ' * len(name), 'draw% ', {k: v['samples'] for k, v in sh.items()})
json.dump(res, open('d1_shares.json', 'w'), indent=1)
