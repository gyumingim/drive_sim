"""s1 data: mix of (a) r4-style procedural maps + personalities (gen_g: maps.random_map, PMIX / GEN_PMIX switch, defensive
expert) and (b) the 6 special-situation families (scen.py, TRAINING parameter ranges only, held=False).
Same file layout as gen_g.py plus: objs (K,7) / obj_m (K,) perceived static objects, cmd 0..3 (3 = turn-around),
own 0..3 (3 = no signal), signed ego speed, src (-1 map, 0..5 family index in scen.FAMILIES), man (1 = turn-around mode).
policy='' -> expert drives (DART level per episode); policy=ckpt -> the scen student drives, the expert labels (DAgger).
python gen_s.py --episodes 3000 --seed0 1000000 --map_frac 0.5 --out data/s1_d0.npz --procs 8"""
import argparse, json, time, os
import numpy as np
from multiprocessing import Pool
import sim, maps, scen
import gen_g
from gen_g import C_MAX, R_MAX, A_MAX, N_LANE

DUAL10 = os.environ.get('DUAL10', '0') == '1'   # cyc10: also store the cusp-approach expert label (scen.EXPERT_FIX10) as 'wps_fix10'
DUAL11 = os.environ.get('DUAL11', '0') == '1'   # cyc11: also store the stop-sign-margin expert label (scen.EXPERT_FIX11) as 'wps_fix11'
KEYS = gen_g.KEYS + ['objs', 'obj_m', 'src', 'man', 'nav', 'sdone'] + (['wps_fix10'] if DUAL10 else []) + (['wps_fix11'] if DUAL11 else [])
_net = None


def src_of(seed, map_frac, fams):
    g = np.random.default_rng(seed + 4_242_000)
    return 'map' if g.random() < map_frac else fams[int(g.integers(len(fams)))]


def _lane_idx(lp, e):
    d = np.linalg.norm(lp - np.array([e['x'], e['y']]), axis=-1).min(-1)
    li = np.full(N_LANE, -1, np.int16); o_ = np.argsort(d)[:N_LANE]; li[:len(o_)] = o_
    return li


def sample_map(w, lp):
    s = gen_g.sample(w, lp)
    s['objs'] = np.zeros((scen.MAX_OBJ, 7), np.float32); s['obj_m'] = np.zeros(scen.MAX_OBJ, np.float32)
    s['src'] = np.int8(-1); s['man'] = np.int8(0); s['nav'] = np.zeros(7, np.float32); s['sdone'] = np.float32(0)
    return s


def sample_scen(w, lp):
    s = scen.sample_s(w)
    s['lights'] = np.zeros((A_MAX, 2), np.int8); s['lane_idx'] = _lane_idx(lp, w.ego)
    s['src'] = np.int8(scen.FAMILIES.index(w.mp.fam)); s['man'] = np.int8(w.mode == 'man')
    return s


def run(args):
    """Safety net: an episode that raises (builder / sim bug) is skipped and logged instead of killing the whole run."""
    try:
        return _run(args)
    except Exception as e:
        import traceback
        return dict(error=repr(e)[:300], trace=traceback.format_exc()[-1500:], job=list(map(str, args)))


def _run(args):
    seed, every, level, policy, src = args
    global _net
    sim.DEADZONE = 0.5
    if policy and _net is None:
        import torch
        from model import load_student
        torch.set_num_threads(1); _net = load_student(policy)
    if src == 'map':
        mp = maps.random_map(seed)
        w = maps.GWorld(mp, seed, dart=0.0 if policy else level, pmix=gen_g.PMIX, defensive=True)
        lp, lt, lm = maps.lane_chunks_g(mp); sp, sh, sl = maps.sig_static_g(mp)
        expert, samp, kind = maps.expert_plan_g, sample_map, mp.note
    else:
        mp = scen.BUILDERS[src](seed, held=False)
        w = scen.SWorld(mp, seed, dart=0.0 if policy else level)
        lp, lt, lm = scen.lane_chunks_s(mp)
        sp, sh, sl = np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        expert, samp, kind = scen.expert_plan_s, sample_scen, src
    assert len(lp) <= C_MAX and len(lm) <= R_MAX, (src, len(lp), len(lm))
    out = {k: [] for k in KEYS}
    while True:
        wps = expert(w)
        if w.step_i % every == 0:
            for k, v in samp(w, lp).items():
                out[k].append(v)
            out['wps'].append(wps.astype(np.float32))
            if DUAL10:
                if src != 'map' and w.mode == 'man':
                    old = scen.EXPERT_FIX10; scen.EXPERT_FIX10 = True
                    try:
                        wf = expert(w)
                    finally:
                        scen.EXPERT_FIX10 = old
                else:
                    wf = wps
                out['wps_fix10'].append(wf.astype(np.float32))
            if DUAL11:
                if src != 'map' and w.mode == 'drive':
                    old = scen.EXPERT_FIX11; scen.EXPERT_FIX11 = True
                    try:
                        wf = expert(w)
                    finally:
                        scen.EXPERT_FIX11 = old
                else:
                    wf = wps
                out['wps_fix11'].append(wf.astype(np.float32))
        if policy:
            import student_s
            act = student_s.plan_s(_net, w)
        else:
            act = wps
        if w.step(act):
            break
    tab = dict(lane_pts=np.asarray(lp, np.float32), lane_type=lt, route_mask=lm, sig_pos=sp, sig_head=sh, sig_left=sl, kind=kind)
    if len(maps._TOK) > 50:
        maps._TOK.clear()
    near = sorted(getattr(w, 'near', [])); amb = getattr(w, 'ambush', None)
    return {k: np.stack(v) for k, v in out.items()}, tab, w.metrics(), near, amb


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
    jobs = [(s, a.every, lv[s % len(lv)], a.policy, src_of(s, a.map_frac, fams)) for s in range(a.seed0, a.seed0 + a.episodes)]
    E = a.episodes
    D = {k: [] for k in KEYS}; ep, mi = [], []
    M = dict(lane_pts=np.zeros((E, C_MAX, 10, 2), np.float32), lane_type=np.zeros((E, C_MAX), np.int8),
             route_mask=np.zeros((E, R_MAX, C_MAX), np.uint8), sig_pos=np.zeros((E, 2 * A_MAX, 2), np.float32),
             sig_head=np.zeros((E, 2 * A_MAX), np.float32), sig_left=np.zeros((E, 2 * A_MAX), np.float32),
             sig_valid=np.zeros((E, 2 * A_MAX), np.uint8), lane_valid=np.zeros((E, C_MAX), np.uint8))
    by_src, kinds, near, amb, skipped = {}, [], [], [], []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap(run, jobs, chunksize=2)):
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
            by_src.setdefault(jobs[i][4], []).append(m); kinds.append(tab['kind']); near += nr; amb.append(ab)
            if (i + 1) % 250 == 0:
                print(f'{i + 1}/{E} episodes, {time.time() - t0:.0f}s', flush=True)
    out = {k: np.concatenate(v) for k, v in D.items()}
    out['episode'] = np.array(ep, np.int64); out['map'] = np.array(mi, np.int32)
    out.update({'tab_' + k: v for k, v in M.items()})
    np.savez(a.out, **out)
    agg = {s: dict(n=len(ms), **{k: round(float(np.mean([m[k] for m in ms])), 4) for k in ('completed', 'collision_car', 'collision_ped', 'timeout', 'avg_speed')
                                 if all(k in m for m in ms)}) for s, ms in by_src.items()}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_x12', uns_wide12=scen.UNS_WIDE12, dual10=DUAL10, dual11=DUAL11, expert_fix11_default=scen.EXPERT_FIX11, stop_back11=scen.STOP_BACK11, expert_fix10_default=scen.EXPERT_FIX10, expert_a10=scen.EXPERT_A10, episodes=E, seed0=a.seed0, samples=int(len(out['wps'])), policy=a.policy,
                levels=lv, map_frac=a.map_frac, fams=fams, pmix=gen_g.PMIX, driver_metrics_by_src=agg,
                samples_by_src={str(k): int((out['src'] == k).sum()) for k in np.unique(out['src'])}, man_samples=int(out['man'].sum()),
                map_kinds={k: kinds.count(k) for k in set(kinds)}, near_violators={k: near.count(k) for k in set(near)},
                ambush={str(k): amb.count(k) for k in set(amb)}, skipped=skipped, seconds=round(time.time() - t0, 1))
    json.dump(info, open(a.out.replace('.npz', '_info.json'), 'w'), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str))
