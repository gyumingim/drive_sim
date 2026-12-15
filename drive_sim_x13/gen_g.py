"""r4 data: procedural maps (maps.random_map) + agent personalities (PMIX_TRAIN) + defensive expert labels.
Every sample stores the ego's perceived object list, its next-junction command/light/stop distance, the 40 nearest lane
chunks (indices into its map's chunk table) and the expert's clean plan. Map tables are stored once per episode.
policy='' -> the expert drives (DART perturbation by level); policy=ckpt -> the student drives (DAgger)."""
import argparse, json, time, os
import numpy as np
from multiprocessing import Pool
import sim, maps

C_MAX, R_MAX, A_MAX, N_LANE = 160, 48, 8, 40
KEYS = ['ego', 'cars', 'car_m', 'peds', 'ped_m', 'lights', 'route', 'cmd', 'own', 'stopd', 'lane_idx', 'wps']
_net = None
# --pmix danger (night cycle 1): more rule-breakers + ambush 0.85; default = maps.PMIX_TRAIN (r4 recipe). Set via env so spawned workers see it.
PMIX_DANGER = dict(car=[0.50, 0.13, 0.13, 0.11, 0.13], ped=[0.60, 0.15, 0.25], ambush=0.85)
PMIX = PMIX_DANGER if os.environ.get('GEN_PMIX') == 'danger' else maps.PMIX_TRAIN


def sample(w, lp_mid):
    o = sim.observe(w, car_r=90.0, max_cars=24, ped_r=60.0, perceived=True)
    r = w.route; e = w.ego; x = r.next_crossing(e['s']); L = np.asarray(o['lights'])
    lights = np.full((A_MAX, 2), 2, np.int8); lights[:len(L)] = L
    d = np.linalg.norm(lp_mid - np.array([e['x'], e['y']]), axis=-1).min(-1)
    li = np.full(N_LANE, -1, np.int16); o_ = np.argsort(d)[:N_LANE]; li[:len(o_)] = o_
    return dict(ego=o['ego'], cars=o['cars'], car_m=o['car_m'], peds=o['peds'], ped_m=o['ped_m'], lights=lights,
                route=np.int16(r.id), cmd=np.int8(x['turn']), own=np.int8(L[x['ain']][1 if x['turn'] == 0 else 0]),
                stopd=np.float32(x['s_stop'] - (e['s'] + sim.CAR_L / 2)), lane_idx=li)


def run(args):
    seed, every, level, policy = args
    global _net
    sim.DEADZONE = 0.5
    mp = maps.random_map(seed)
    if policy and _net is None:
        import torch
        from model import load_student
        torch.set_num_threads(1); _net = load_student(policy)
    w = maps.GWorld(mp, seed, dart=0.0 if policy else level, pmix=PMIX, defensive=True)
    lp, lt, lm = maps.lane_chunks_g(mp); sp, sh, sl = maps.sig_static_g(mp)
    assert len(lp) <= C_MAX and len(mp.routes) <= R_MAX and len(mp.A) <= A_MAX, (len(lp), len(mp.routes))
    out = {k: [] for k in KEYS}
    while True:
        wps = maps.expert_plan_g(w)
        if w.step_i % every == 0:
            smp = sample(w, lp)
            for k, v in smp.items():
                out[k].append(v)
            out['wps'].append(wps.astype(np.float32))
        act = maps.plan_g(_net, w) if policy else wps
        if w.step(act):
            break
    tab = dict(lane_pts=lp, lane_type=lt, route_mask=lm, sig_pos=sp, sig_head=sh, sig_left=sl, kind=mp.note)
    if len(maps._TOK) > 50:
        maps._TOK.clear()
    return {k: np.stack(v) for k, v in out.items()}, tab, w.metrics(), sorted(w.near), w.ambush


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=3000)
    ap.add_argument('--seed0', type=int, default=1_000_000)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--levels', default='0,0.5,1.0')
    ap.add_argument('--policy', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time(); lv = [float(x) for x in a.levels.split(',')]
    jobs = [(s, a.every, lv[s % len(lv)], a.policy) for s in range(a.seed0, a.seed0 + a.episodes)]
    D = {k: [] for k in KEYS}; ep, mi = [], []
    M = dict(lane_pts=np.zeros((a.episodes, C_MAX, 10, 2), np.float32), lane_type=np.zeros((a.episodes, C_MAX), np.int8),
             route_mask=np.zeros((a.episodes, R_MAX, C_MAX), np.uint8), sig_pos=np.zeros((a.episodes, 2 * A_MAX, 2), np.float32),
             sig_head=np.zeros((a.episodes, 2 * A_MAX), np.float32), sig_left=np.zeros((a.episodes, 2 * A_MAX), np.float32),
             sig_valid=np.zeros((a.episodes, 2 * A_MAX), np.uint8), lane_valid=np.zeros((a.episodes, C_MAX), np.uint8))
    mets, kinds, near, amb = [], [], [], []
    with Pool(a.procs) as p:
        for i, (d, tab, m, nr, ab) in enumerate(p.imap(run, jobs, chunksize=4)):
            for k in KEYS:
                D[k].append(d[k])
            n = len(d['wps']); ep += [jobs[i][0]] * n; mi += [i] * n
            C, R, S = len(tab['lane_pts']), len(tab['route_mask']), len(tab['sig_pos'])
            M['lane_pts'][i, :C] = tab['lane_pts']; M['lane_type'][i, :C] = tab['lane_type']; M['lane_valid'][i, :C] = 1
            M['route_mask'][i, :R, :C] = tab['route_mask']
            M['sig_pos'][i, :S] = tab['sig_pos']; M['sig_head'][i, :S] = tab['sig_head']; M['sig_left'][i, :S] = tab['sig_left']; M['sig_valid'][i, :S] = 1
            mets.append(m); kinds.append(tab['kind']); near += nr; amb.append(ab)
            if (i + 1) % 250 == 0:
                print(f'{i + 1}/{a.episodes} episodes, {time.time() - t0:.0f}s', flush=True)
    out = {k: np.concatenate(v) for k, v in D.items()}
    out['episode'] = np.array(ep, np.int64); out['map'] = np.array(mi, np.int32)
    out.update({'tab_' + k: v for k, v in M.items()})
    np.savez(a.out, **out)
    agg = {k: float(np.mean([m[k] for m in mets])) for k in mets[0]}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), episodes=a.episodes, seed0=a.seed0, samples=int(len(out['wps'])), policy=a.policy,
                levels=lv, pmix=PMIX, driver_metrics=agg, map_kinds={k: kinds.count(k) for k in set(kinds)},
                near_violators={k: near.count(k) for k in set(near)}, ambush={str(k): amb.count(k) for k in set(amb)},
                seconds=round(time.time() - t0, 1))
    json.dump(info, open(a.out.replace('.npz', '_info.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))
