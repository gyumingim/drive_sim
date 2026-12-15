"""cyc8 (c): turn-around samples per training file. python diag/d2_data.py -> diag/d2_data.json
Per file: samples, man (turn-around mode) samples, approach (cmd=turn-around, not man), man episodes, per-episode
reverse-label presence (episodes whose man labels never point backwards = signature of the old 0-segment planner),
'empty' labels (man and plan < 0.2 m), stationary share, nav present / nav zero inside man (s4+ files)."""
import json, time, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
FILES = {
    'r4_d0': '../drive_sim/data/r4_d0.npz', 'r4_d1': '../drive_sim/data/r4_d1.npz', 'r4_d2': '../drive_sim/data/r4_d2.npz',
    's1_d0': '../drive_sim_x/data/s1_d0.npz', 's1_d1': '../drive_sim_x/data/s1_d1.npz', 's1_d2': '../drive_sim_x/data/s1_d2.npz',
    's2_d0': '../drive_sim_x/data/s2_d0.npz', 's2_d1': '../drive_sim_x/data/s2_d1.npz', 's2_d2': '../drive_sim_x/data/s2_d2.npz',
    's3_d0': '../drive_sim_x/data/s3_d0.npz', 's3_d1': '../drive_sim_x/data/s3_d1.npz', 's3_d2': '../drive_sim_x/data/s3_d2.npz',
    's4_d0': '../drive_sim_x5/data/s4_d0.npz', 's4_d1': '../drive_sim_x5/data/s4_d1.npz', 's4_d2': '../drive_sim_x5/data/s4_d2.npz',
    's5_d1': '../drive_sim_x6/data/s5_d1.npz', 's6_d0': '../drive_sim_x7/data/s6_d0.npz', 's6_d1': '../drive_sim_x7/data/s6_d1.npz',
    's6_d2': '../drive_sim_x7/data/s6_d2.npz'}
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), files={})
for k, f in FILES.items():
    p = np.load(f)
    n = len(p['wps'])
    if 'man' not in p.files:
        out['files'][k] = dict(path=f, samples=n, man=0, note='old gen_g file (no man field)'); print(k, n, 'no man'); continue
    man = p['man'] > 0; cmd = p['cmd']; wps = p['wps']; ep = p['episode']; v = p['ego'][:, 3]
    appr = (cmd == 3) & ~man
    pl = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    nrm = np.linalg.norm(wps, axis=-1); mv = nrm > 0.2
    first = np.where(mv.any(1), mv.argmax(1), 0)
    back = mv.any(1) & (wps[np.arange(n), first, 0] < -0.05)
    r = dict(path=f, mtime=time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(f))), samples=n, man=int(man.sum()),
             man_pct=round(100 * man.mean(), 2), approach=int(appr.sum()))
    if man.any():
        eps = np.unique(ep[man]); r['man_episodes'] = int(len(eps))
        per = {e: (man & (ep == e)) for e in eps}
        rev_eps = sum(bool((back & m_).any()) for m_ in per.values())
        r['man_eps_with_reverse_label'] = int(rev_eps); r['man_eps_without_reverse_label'] = int(len(eps) - rev_eps)
        cnt = np.array([m_.sum() for m_ in per.values()])
        r['man_per_ep_median'] = float(np.median(cnt)); r['man_per_ep_max'] = int(cnt.max())
        r['man_label_reverse_pct'] = round(100 * float(back[man].mean()), 1)
        r['man_label_empty_pct'] = round(100 * float((pl[man] < 0.2).mean()), 1)
        r['man_stationary_pct'] = round(100 * float((np.abs(v[man]) < 0.05).mean()), 1)
        r['man_v_neg_pct'] = round(100 * float((v[man] < -0.05).mean()), 1)
        if 'nav' in p.files:
            nv = p['nav'][man]; r['nav_zero_in_man_pct'] = round(100 * float((np.abs(nv).sum(1) == 0).mean()), 2)
            r['nav_gear_rev_pct'] = round(100 * float((nv[:, 1] > 0.5).mean()), 1)
            # label direction agrees with nav gear (when the label moves)
            g = np.where(nv[:, 1] > 0.5, -1, 1); lm = mv[man].any(1); lb = np.where(back[man], -1, 1)
            r['label_dir_matches_gear_pct'] = round(100 * float((g[lm] == lb[lm]).mean()), 1) if lm.any() else None
        else:
            r['nav'] = 'absent (pre-s4 file)'
    out['files'][k] = r; print(k, json.dumps(r), flush=True)
json.dump(out, open('diag/d2_data.json', 'w'), indent=1)
