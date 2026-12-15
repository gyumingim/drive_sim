"""r2: obstacle sub-scene counts per file (train split, weight>0 = not stale_obs files) and effective draw under r1b vs s12 samplers.
gate = obstacle-zone decision states: -2 < stopd < 15 (distance to the borrow-zone entry line), |v| < 1.5
  gate_go   = gate & expert plan length > 3 m  (start / continue the borrow)
  gate_hold = gate & plan length < 0.5 m      (wait for a gap)
borrow = label lateral max > 1 m (inside the borrow manoeuvre)
Output logs/obs_subscenes.json"""
import json, os, time
import numpy as np
import r1data, scen
OBS = scen.FAMILIES.index('obs')
inv = json.load(open('logs/inventory.json'))
rows = []
for rel, stale, _, in12 in r1data.FILES:
    if stale: continue
    p = np.load(os.path.join(r1data.S, rel))
    if 'src' not in p.files: continue
    o = (p['src'] == OBS) & (p['episode'] % 20 != 0)
    if not o.any(): continue
    lab = 'wps_fix11' if 'wps_fix11' in p.files else 'wps'
    w = p[lab][o]; v = p['ego'][o][:, 3]; sd = p['stopd'][o]
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(w), 1, 2), np.float32), w], 1), axis=1), axis=-1).sum(-1)
    gate = (sd > -2) & (sd < 15) & (np.abs(v) < 1.5)
    info = json.load(open(os.path.join(r1data.S, rel[:-4] + '_info.json'))) if os.path.exists(os.path.join(r1data.S, rel[:-4] + '_info.json')) else {}
    rows.append(dict(file=rel.split('/')[-1], in_s12=in12, policy=info.get('policy', '?'), n=int(o.sum()), gate=int(gate.sum()), gate_go=int((gate & (plen > 3)).sum()),
                     gate_hold=int((gate & (plen < 0.5)).sum()), borrow=int((np.abs(w[:, :, 1]).max(1) > 1).sum()),
                     eps=int(len(np.unique(p['episode'][o])))))
# effective draw shares of obs samples: r1b = uniform over all obs train samples (bucket obs/other) ; s12 = 0.5 uniform over s12 files' train samples + 0.5 recent-8
fs12 = [f for f in inv['files'] if f['in_s12']]; nall = sum(f['n_train_all'] for f in fs12)
rec = [f['file'].split('/')[-1] for f in fs12 if any(r in f['file'] for r in r1data.S12_RECENT)]; nrec = sum(f['n_train_all'] for f in fs12 if f['file'].split('/')[-1] in rec)
ntr = {f['file'].split('/')[-1]: f['n_train_all'] for f in inv['files']}
for r in rows:
    r['p12'] = (0.5 / nall + (0.5 / nrec if r['file'] in rec else 0)) if r['in_s12'] else 0.0
tot = {k: sum(r[k] for r in rows) for k in ('n', 'gate', 'gate_go', 'gate_hold', 'borrow')}
t12 = {k: sum(r[k] * r['p12'] for r in rows) for k in tot}
N = tot['n']; N12 = t12['n']
share = dict(r1b={k: round(tot[k] / N, 4) for k in tot}, s12={k: round(t12[k] / N12, 4) for k in tot})
stud = [r for r in rows if r['policy'] not in ('expert', '선생님', None, '?') and 'student' in str(r['policy']) or str(r['policy']).endswith('.pt')]
share['student_driven_frac'] = dict(r1b=round(sum(r['n'] for r in stud) / N, 3), s12=round(sum(r['n'] * r['p12'] for r in stud) / N12, 3))
share['c11d0_c12d0_frac'] = dict(r1b=round(sum(r['n'] for r in rows if r['file'] in ('c11_d0.npz', 'c12_d0.npz')) / N, 3),
                                 s12=round(sum(r['n'] * r['p12'] for r in rows if r['file'] in ('c11_d0.npz', 'c12_d0.npz')) / N12, 3))
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['r1data.FILES', 'logs/inventory.json'], rows=rows, totals=tot, share_within_obs=share), open('logs/obs_subscenes.json', 'w'), indent=1)
print(f"{'file':14s} {'s12':>3s} {'n':>7s} {'gate':>6s} {'go':>5s} {'hold':>6s} {'borrow':>7s} policy")
for r in rows: print(f"{r['file']:14s} {int(r['in_s12']):3d} {r['n']:7d} {r['gate']:6d} {r['gate_go']:5d} {r['gate_hold']:6d} {r['borrow']:7d} {r['policy']}")
print(json.dumps(tot)); print(json.dumps(share, indent=0))
