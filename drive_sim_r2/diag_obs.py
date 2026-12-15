"""r2 STEP 1 diagnosis: what do students do in obstacle timeouts? Fresh DIAGNOSIS seeds (not EVAL-R1, not training):
obs_h 1,510,000,000+, obs_t 1,511,000,000+. Drivers: r1b_s0/s1/s2, s12, expert. Per episode: outcome + trace features.
Expert takeover: when a student timed out, replay the same seed with the student until it has been stopped (|v|<0.3) for 50 steps (5 s)
for the first time, then the expert drives from that state -> does the expert finish?  Output diag/obs_diag.json"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import sim, scen, scen_eval
S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CK = dict(r1b_s0='data/r1b_s0.pt', r1b_s1='data/r1b_s1.pt', r1b_s2='data/r1b_s2.pt', s12=os.path.join(S, 'drive_sim_x15/data/student_s12.pt'), expert='')
_nets = {}


def net(name):
    if name not in _nets:
        import torch; from model import load_student
        torch.set_num_threads(1); _nets[name] = load_student(CK[name])
    return _nets[name]


def drive(held, seed, name, takeover_after=None):
    import student_s
    sim.DEADZONE = 0.5
    mp = scen.BUILDERS['obs'](seed, held=held); w = scen.SWorld(mp, seed)
    bp = mp.paths[mp.ego['bypass']]; z = bp.zones[0]
    tr = []; still = 0; took = None
    while True:
        use_exp = name == 'expert' or (took is not None)
        wps = scen.expert_plan_s(w) if use_exp else student_s.plan_s(net(name), w)
        e = w.ego
        sb, lat = bp.project(np.array([e['x'], e['y']]))
        # oncoming cars: nearest along-distance ahead in the opposite lane (world distance proxy)
        opp = [float(np.hypot(c['p'][0] - e['x'], c['p'][1] - e['y'])) for c in w.cars if c['r'].name == 'oncoming']
        tr.append((w.step_i, round(float(sb), 2), round(float(lat), 2), round(e['v'], 2), int(w.switched), round(min(opp) if opp else 999, 1),
                   round(float(np.abs(wps[:, 1]).max()), 2), round(float(np.linalg.norm(wps[-1])), 2)))
        still = still + 1 if abs(e['v']) < 0.3 else 0
        if takeover_after is not None and took is None and still >= takeover_after and w.step_i > 30:
            took = w.step_i
        if w.step(wps):
            break
    m = w.metrics(); m['coll_fault'] = m.get('coll_fault', 0)
    return mp, z, tr, scen_eval.outcome(m), took


def feats(mp, z, tr, out):
    a = np.array(tr, dtype=float)
    s, lat, v, sw, opp, latmax, plen = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6], a[:, 7]
    line = z['line']; stop = np.abs(v) < 0.3
    stops = int(((~stop[:-1]) & stop[1:]).sum())   # number of stop onsets
    # longest stop streak and where
    best, cur, at = 0, 0, -1
    for i, st in enumerate(stop):
        cur = cur + 1 if st else 0
        if cur > best: best, at = cur, i
    s_at = float(s[at]) if at >= 0 else None
    stopped_near = stop & (s > line - 25) & (s < line + 5)
    clear_wait = stopped_near & (opp > 60)          # stopped near the zone entry while no oncoming car within 60 m
    return dict(out=out, final_s=round(float(s[-1]), 1), line=round(line, 1), s_goal=round(float(mp.paths[1].s_goal), 1), steps=len(tr),
                switched=bool(sw[-1]), stops=stops, longest_stop=best, longest_stop_s_rel=None if s_at is None else round(s_at - line, 1),
                stopped_near_line=int(stopped_near.sum()), stopped_near_line_clear60=int(clear_wait.sum()),
                passed_line=bool((s > line + 3).any()), max_lat=round(float(lat.max()), 2), plan_lat_max_when_stopped=round(float(latmax[stop].max()) if stop.any() else 0, 2),
                plan_len_when_stopped_mean=round(float(plen[stopped_near].mean()) if stopped_near.any() else -1, 2),
                frac_still=round(float(stop.mean()), 3))


def job(a):
    held, seed, name = a
    mp, z, tr, out, _ = drive(held, seed, name)
    r = dict(held=held, seed=seed, name=name, **feats(mp, z, tr, out))
    if name != 'expert' and out == 'timeout':
        _, _, tr2, out2, took = drive(held, seed, name, takeover_after=50)
        r['takeover'] = dict(at=took, out=out2)
    return r


if __name__ == '__main__':
    nh, nt = int(sys.argv[1]), int(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    jobs = [(True, 1_510_000_000 + i, n) for i in range(nh) for n in CK] + [(False, 1_511_000_000 + i, n) for i in range(nt) for n in CK]
    t0 = time.time(); res = []
    with Pool(procs) as p:
        for k, r in enumerate(p.imap_unordered(job, jobs, chunksize=2)):
            res.append(r)
            if (k + 1) % 100 == 0: print(k + 1, len(jobs), f'{time.time() - t0:.0f}s', flush=True)
    os.makedirs('diag', exist_ok=True)
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(ckpts=CK, obs_h_seed0=1_510_000_000, n_h=nh, obs_t_seed0=1_511_000_000, n_t=nt,
                                                                          takeover='expert after 50 still steps'),
                   flags=dict(EXPERT_FIX11=scen.EXPERT_FIX11, CTRL_FIX9=scen.CTRL_FIX9, PYTHONIOENCODING=os.environ.get('PYTHONIOENCODING')),
                   rows=sorted(res, key=lambda r: (r['held'], r['seed'], r['name']))), open('diag/obs_diag.json', 'w'), indent=0)
    print('done', f'{time.time() - t0:.0f}s')
