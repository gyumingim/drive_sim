"""rl2 CONTROL arm data (from rl1 gen_ctl): r2 drives, the expert labels (DAgger), scenario mix = short.MIX2 (same as the RL arm, incl.
short-start intersection episodes), training-range layouts. Same file layout / flags as gen_s.py (run with DUAL11=1 STUCK_CUT=100).
Short-start sources are registered as pseudo-builders scen.BUILDERS[src] = short.build(src, seed) so gen_s._run builds exactly the same worlds
as short.make_world (SWorld(mp, seed, dart 0 when a policy drives); 'map' = maps.random_map + GWorld(PMIX, defensive) in both).
python gen_ctl.py --episodes 20160 --seed0 230000000 --policy data/student_r2.pt --out data/ctl_d0.npz --procs 12"""
import gen_s, rl, scen, short
from gen_s import *

for _s in short.SHORT:
    scen.BUILDERS[_s] = (lambda src: (lambda seed, held=False: short.build(src, seed)))(_s)


def run_ctl(args):
    return gen_s.run(args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=3000)
    ap.add_argument('--seed0', type=int, default=1_000_000)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--levels', default='0,0.5,1.0')
    ap.add_argument('--map_frac', type=float, default=0.5, help='share of r4-style procedural-map episodes; rest = scenario families')
    ap.add_argument('--fams', default=','.join(scen.FAMILIES))
    ap.add_argument('--policy', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time(); lv = [float(x) for x in a.levels.split(',')]; fams = a.fams.split(',')
    if CLO_FAR15:   # cyc15: first E seeds from seed0 whose clo map is the 'far' (dead-end, turnaround) variant; others skipped (logged)
        jobs, s, nskip = [], a.seed0, 0
        while len(jobs) < a.episodes:
            if scen.BUILDERS['clo'](s, held=False).params['variant'] == 'far':
                jobs.append((s, a.every, lv[s % len(lv)], a.policy, 'clo'))
            else:
                nskip += 1
            s += 1
        print(f'CLO_FAR15: {len(jobs)} far seeds {a.seed0}..{s - 1}, {nskip} near skipped', flush=True)
    else:
        jobs = [(s, a.every, lv[s % len(lv)], a.policy, short.src_of(s)) for s in range(a.seed0, a.seed0 + a.episodes)]
    E = a.episodes
    D = {k: [] for k in KEYS}; ep, mi = [], []
    M = dict(lane_pts=np.zeros((E, C_MAX, 10, 2), np.float32), lane_type=np.zeros((E, C_MAX), np.int8),
             route_mask=np.zeros((E, R_MAX, C_MAX), np.uint8), sig_pos=np.zeros((E, 2 * A_MAX, 2), np.float32),
             sig_head=np.zeros((E, 2 * A_MAX), np.float32), sig_left=np.zeros((E, 2 * A_MAX), np.float32),
             sig_valid=np.zeros((E, 2 * A_MAX), np.uint8), lane_valid=np.zeros((E, C_MAX), np.uint8))
    by_src, kinds, near, amb, skipped, plog = {}, [], [], [], [], []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap(run_ctl, jobs, chunksize=2)):
            if isinstance(r, dict):
                skipped.append(r); print('SKIPPED episode', r['job'], r['error'], flush=True); continue
            d, tab, m, nr, ab = r
            for k in KEYS:
                D[k].append(d[k])
            n = len(d['wps']); ep += [jobs[i][0]] * n; mi += [i] * n
            C, R, S = len(tab['lane_pts']), len(tab['route_mask']), len(tab['sig_pos'])
            M['lane_pts'][i, :C] = tab['lane_pts']; M['lane_type'][i, :C] = tab['lane_type']; M['lane_valid'][i, :C] = 1
            M['route_mask'][i, :R, :C] = tab['route_mask']
            if S:
                M['sig_pos'][i, :S] = tab['sig_pos']; M['sig_head'][i, :S] = tab['sig_head']; M['sig_left'][i, :S] = tab['sig_left']; M['sig_valid'][i, :S] = 1
            if 'pert_log' in m:
                plog.append(dict(seed=jobs[i][0], log=m.pop('pert_log'), stop_viol=int(m['stop_viol']), coll_car=int(m['collision_car']), completed=int(m['completed'])))
            by_src.setdefault(jobs[i][4], []).append(m); kinds.append(tab['kind']); near += nr; amb.append(ab)
            if (i + 1) % 250 == 0:
                print(f'{i + 1}/{E} episodes, {time.time() - t0:.0f}s', flush=True)
    out = {k: np.concatenate(v) for k, v in D.items()}
    out['episode'] = np.array(ep, np.int64); out['map'] = np.array(mi, np.int32)
    out.update({'tab_' + k: v for k, v in M.items()})
    np.savez(a.out, **out)
    agg = {s: dict(n=len(ms), **{k: round(float(np.mean([m[k] for m in ms])), 4) for k in ('completed', 'collision_car', 'collision_ped', 'timeout', 'avg_speed', 'stuck_cut')
                                 if all(k in m for m in ms)}) for s, ms in by_src.items()}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_rl2', mix=short.MIX2, stuck_cut=STUCK_CUT, n_stuck_cut=int(sum(m.get('stuck_cut', 0) for ms in by_src.values() for m in ms)), argv=__import__('sys').argv, uns_wide12=scen.UNS_WIDE12, allway13=scen.ALLWAY13, uns_ctrl13=scen.UNS_CTRL13, dual10=DUAL10, dual11=DUAL11, expert_fix11_default=scen.EXPERT_FIX11, stop_back11=scen.STOP_BACK11, expert_fix10_default=scen.EXPERT_FIX10, expert_a10=scen.EXPERT_A10, episodes=E, seed0=a.seed0, samples=int(len(out['wps'])), policy=a.policy,
                levels=lv, map_frac=a.map_frac, fams=fams, pmix=gen_g.PMIX, driver_metrics_by_src=agg,
                samples_by_src={str(k): int((out['src'] == k).sum()) for k in np.unique(out['src'])}, man_samples=int(out['man'].sum()),
                map_kinds={k: kinds.count(k) for k in set(kinds)}, near_violators={k: near.count(k) for k in set(near)},
                ambush={str(k): amb.count(k) for k in set(amb)}, skipped=skipped, pert14=PERT14,
                pert_summary=({k: sum(1 for q in plog for x in q['log'] if x['kind'] == k and ('trig_t' in x or k == 'none')) for k in PKINDS} if PERT14 else None),
                pert_samples=({str(k): int((out['pert'] == k).sum()) for k in range(5)} if PERT14 else None), pert_episodes=plog if (PERT14 or PERT15) else None, pert15=PERT15, clo_far15=CLO_FAR15, seed_list=[j[0] for j in jobs],
                pert15_samples=({str(k): int((out['pert'] == k).sum()) for k in (0, 5, 6, 7)} if PERT15 else None), seconds=round(time.time() - t0, 1))
    json.dump(info, open(a.out.replace('.npz', '_info.json'), 'w'), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str))
