"""cyc16: statistics of PERT16 files. python a16_stats.py f1.npz [f2.npz ...]
Per release (launch_off / lead_off / late_off): failure = an ego at-fault collision, stop violation or off-route within 8 s (80 steps) after the release.
Recovery samples = samples while a perturbation is on (pert 8/9/10) or within 3 s after its release, whose expert label (wps_fix11 if present) corrects:
launch -> label hold (plan < 0.5 m); lead -> label plan < 0.8 * the 4 s constant-speed distance; late -> same braking rule."""
import sys, json, time
import numpy as np
tot = {}
for f in sys.argv[1:]:
    info = json.load(open(f.replace('.npz', '_info.json'), encoding='utf-8'))
    p = np.load(f); lab = p['wps_fix11'] if 'wps_fix11' in p.files else p['wps']
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(lab), 1, 2), np.float32), lab], 1), axis=1), axis=-1).sum(-1)
    v = np.abs(p['ego'][:, 3]); ep = p['episode']; pert = p['pert']
    rel = {'launch': [0, 0], 'lead': [0, 0], 'late': [0, 0]}; byk = {}; fails = []
    win = np.zeros(len(ep), np.int8)   # 8/9/10 = in a post-release window of that kind
    starts = {s: i for i, s in reversed(list(enumerate(ep)))}
    for q in info['pert_episodes']:
        evs = q.get('events') or []
        bad = [e['t'] for e in evs if (e['type'] in ('collision_car', 'collision_ped', 'collision_obj') and e.get('fault')) or e['type'] in ('stop_viol', 'off_route')]
        i0 = starts.get(q['seed'])
        for x in q['log']:
            if not x['k'].endswith('_off'):
                if x['k'] == 'launch':
                    byk[x.get('zk')] = byk.get(x.get('zk'), 0) + 1
                continue
            k = x['k'][:-4]; rel[k][0] += 1
            if any(x['t'] <= t <= x['t'] + 80 for t in bad):
                rel[k][1] += 1; fails.append(dict(seed=q['seed'], k=k, t=x['t'], tags=q.get('tags'), ev=evs))
            if i0 is not None:
                a, b = i0 + (x['t'] + 1) // 2, i0 + (x['t'] + 30) // 2
                sl = slice(a, b + 1); m = ep[sl] == q['seed']; idx = np.arange(a, b + 1)[m[:len(np.arange(a, b + 1))]] if b >= a else []
                win[idx] = {'launch': 8, 'lead': 9, 'late': 10}[k]
    corr = np.where(plen < 0.5, 1, 0).astype(bool)
    brake = plen < 0.8 * 4.0 * v
    rec = {'launch': int((((pert == 8) | (win == 8)) & corr).sum()), 'lead': int((((pert == 9) | (win == 9)) & brake & (v > 1)).sum()),
           'late': int((((pert == 10) | (win == 10)) & brake & (v > 1)).sum())}
    r = dict(file=f, episodes=info['episodes'], samples=int(len(ep)), pert_on={str(k): int((pert == k).sum()) for k in (8, 9, 10)}, releases=rel,
             launch_by_zone=byk, recovery_samples=rec, recovery_total=sum(rec.values()),
             release_ok_rate={k: (round(1 - b / a, 4) if a else None) for k, (a, b) in rel.items()},
             driver=info.get('driver_metrics_by_src'), fails=fails[:12], n_fail=len(fails))
    print(json.dumps(r, ensure_ascii=False, default=str))
    for k, (a, b) in rel.items():
        tot.setdefault(k, [0, 0]); tot[k][0] += a; tot[k][1] += b
    tot.setdefault('rec', 0); tot['rec'] += r['recovery_total']; tot.setdefault('samples', 0); tot['samples'] += r['samples']
allrel = sum(tot[k][0] for k in ('launch', 'lead', 'late')); allbad = sum(tot[k][1] for k in ('launch', 'lead', 'late'))
print('TOTAL', json.dumps(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), **tot, release_ok_all=round(1 - allbad / max(allrel, 1), 4))))
