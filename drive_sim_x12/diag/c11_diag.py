"""cyc11 diagnosis: stop-sign approach (post-turnaround in clo, and uns). Diag seeds only:
  held=True 71,000,000.. ; held=False 70,000,000..  (never gate 9000xx/905xxx or finals 9001xx-9002xx/910xxx/920xxx/930xxx)
python diag/c11_diag.py FAM NAME CKPT HELD SEED0 N [TAKE]  -> diag/c11_FAM_NAME_h{HELD}.json   (CKPT '' = expert drives)
Per step while a stop-sign zone is the current zone (nav_cmd zone choice) and within 30 m: d = line - front (m, + = line ahead),
v, sdone bit, stopd input, whether the stop sign static is perceived / inside the student's obj tokens, expert plan (len, 0.5 s speed,
min speed over the plan), student plan. TAKE=1: when the student is within 2.5 m of the line, |v| > 0.25, zone not yet stopped ->
expert takes over from a copy (outcome, did it make a stop / violation).
Run from drive_sim_x11/."""
import sys, os, json, math, copy, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.getcwd())
import sim, scen


def plen(wps):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], wps]), axis=0), axis=1).sum()) if len(wps) else 0.0


def v05(wps):
    return float(np.linalg.norm(wps[0])) / 0.5 if len(wps) else 0.0


def vmin_plan(wps):
    """min segment speed along the plan (waypoints every 0.5 s)"""
    P = np.vstack([[0.0, 0.0], wps]); return float((np.linalg.norm(np.diff(P, axis=0), axis=1) / 0.5).min()) if len(wps) else 0.0


def cur_zone(w):
    if w.turn_pending or w.mode == 'man':
        return None
    r = w.route; front = w.ego['s'] + scen.HL
    for z in r.zones:
        if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
            return z
    return None


def sign_info(w, z):
    """index of the stop-sign static nearest to the zone line point; perceived? within the nearest-MAX_OBJ tokens?"""
    r = w.route; lp = r.pos(z['line'])
    best = None
    for i, o in enumerate(w.statics):
        if o['kind'] == 'stop':
            d = math.hypot(o['p'][0] - lp[0], o['p'][1] - lp[1])
            if best is None or d < best[0]:
                best = (d, i)
    if best is None:
        return None, False, False
    i = best[1]; e = w.ego
    perc = i in w.perc_obj
    idx = sorted(w.perc_obj, key=lambda j: math.hypot(w.statics[j]['p'][0] - e['x'], w.statics[j]['p'][1] - e['y']))[:scen.MAX_OBJ]
    return round(best[0], 2), perc, i in idx


def takeover(w):
    import scen_eval
    w2 = copy.deepcopy(w)
    while True:
        if w2.step(scen.expert_plan_s(w2)):
            break
    m = w2.metrics()
    return scen_eval.outcome(m), int(m['stop_viol'])


_nets = {}


def job(args):
    fam, seed, held, name, ckpt, take = args
    import scen_eval
    sim.DEADZONE = 0.5
    net = None
    if ckpt:
        import torch, student_s
        from model import load_student
        if name not in _nets:
            torch.set_num_threads(1); _nets[name] = load_student(ckpt)
        net = _nets[name]
    w = scen.SWorld(scen.BUILDERS[fam](seed, held=held), seed)
    zones = {}; took = []
    while True:
        z = cur_zone(w)
        if z is not None and z.get('stop'):
            d = z['line'] - (w.ego['s'] + scen.HL)
            if d < 30:
                we = scen.expert_plan_s(w)
                ws = None
                if net is not None:
                    import student_s
                    ws = student_s.plan_s(net, w)
                key = z['key']
                post = w.rerouted == 'turn'
                if key not in zones:
                    sd, perc, intok = sign_info(w, z)
                    zones[key] = dict(key=key, post=post, fcfs=bool(z.get('fcfs')), t0=w.step_i, sign_dist=sd, rows=[], first_seen_d=None,
                                      v_at=dict(), min_v_win=9.0, stopped=False, viol=False, took=None)
                Z = zones[key]
                sd, perc, intok = sign_info(w, z)
                if perc and Z['first_seen_d'] is None:
                    Z['first_seen_d'] = round(d, 2)
                if -1.0 <= d <= 3.0:
                    Z['min_v_win'] = min(Z['min_v_win'], abs(w.ego['v']))
                for th in (10, 6, 4, 3, 2, 1, 0):
                    if d < th and th not in Z['v_at']:
                        Z['v_at'][th] = round(w.ego['v'], 3)
                Z['rows'].append(dict(t=w.step_i, d=round(d, 2), v=round(w.ego['v'], 3), sdone=scen.stop_done(w), stopd=round(scen.nav_cmd(w)[1], 2),
                                      perc=perc, intok=intok, pe=round(plen(we), 2), ve=round(v05(we), 3), vme=round(vmin_plan(we), 3),
                                      ps=None if ws is None else round(plen(ws), 2), vs=None if ws is None else round(v05(ws), 3),
                                      vms=None if ws is None else round(vmin_plan(ws), 3)))
                if take and net is not None and Z['took'] is None and d < 2.5 and abs(w.ego['v']) > 0.25 and (0, key) not in w.stopped_ok:
                    o, sv = takeover(w); Z['took'] = dict(d=round(d, 2), v=round(w.ego['v'], 3), out=o, viol=sv)
                act = we if ws is None else ws
            else:
                act = student_s.plan_s(net, w) if net is not None else scen.expert_plan_s(w)
        else:
            if net is not None:
                import student_s
                act = student_s.plan_s(net, w)
            else:
                act = scen.expert_plan_s(w)
        nev = len(w.events)
        done = w.step(act)
        for ev in w.events[nev:]:
            if ev['type'] == 'stop_viol':
                for Z in zones.values():
                    if Z['rows'] and Z['rows'][-1]['t'] >= w.step_i - 2:
                        Z['viol'] = True
        for Z in zones.values():
            if (0, Z['key']) in w.stopped_ok:
                Z['stopped'] = True
        if done:
            break
    m = w.metrics()
    colls = [dict(t=e['t'], type=e['type'], why=e.get('why'), other=e.get('other')) for e in w.events if e['type'].startswith('collision')]
    # where was the ego at a collision: current zone distance + mode
    return dict(seed=seed, turn=w.rerouted == 'turn', out=scen_eval.outcome(m), stop_viol=int(m['stop_viol']), colls=colls,
                fault=bool(m['coll_fault']), zones=list(zones.values()), steps=w.step_i)


def summarize(res):
    zs = [Z for r in res for Z in r['zones']]
    def grp(sel):
        S = [Z for Z in zs if sel(Z)]
        if not S:
            return None
        viol = [Z for Z in S if Z['viol']]; ok = [Z for Z in S if not Z['viol']]
        def prof(G):
            out = {}
            for lo in (-1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20):
                hi = {-1: 0, 0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 8: 10, 10: 15, 15: 20, 20: 30}[lo]
                rows = [x for Z in G for x in Z['rows'] if lo <= x['d'] < hi]
                if not rows:
                    continue
                f = lambda k: round(float(np.mean([abs(x[k]) for x in rows if x[k] is not None])), 3) if any(x[k] is not None for x in rows) else None
                out[f'{lo}..{hi}'] = dict(n=len(rows), v=f('v'), sdone=f('sdone'), perc=f('perc'), intok=f('intok'), pe=f('pe'), ve=f('ve'), vme=f('vme'),
                                          ps=f('ps'), vs=f('vs'), vms=f('vms'))
            return out
        mv = lambda G: round(float(np.median([Z['min_v_win'] for Z in G if Z['min_v_win'] < 9])), 3) if any(Z['min_v_win'] < 9 for Z in G) else None
        tk = [Z['took'] for Z in S if Z['took']]
        return dict(n=len(S), viol=len(viol), stopped=sum(Z['stopped'] for Z in S), min_v_win_med_viol=mv(viol), min_v_win_med_ok=mv(ok),
                    min_v_win_viol=sorted(round(Z['min_v_win'], 2) for Z in viol),
                    sign_perc_never=sum(Z['first_seen_d'] is None for Z in S), first_seen_d_med=round(float(np.median([Z['first_seen_d'] for Z in S if Z['first_seen_d'] is not None])), 2) if any(Z['first_seen_d'] is not None for Z in S) else None,
                    v_at_viol={th: round(float(np.median([Z['v_at'][th] for Z in viol if th in Z['v_at']])), 3) for th in (10, 6, 4, 3, 2, 1, 0) if any(th in Z['v_at'] for Z in viol)},
                    v_at_ok={th: round(float(np.median([Z['v_at'][th] for Z in ok if th in Z['v_at']])), 3) for th in (10, 6, 4, 3, 2, 1, 0) if any(th in Z['v_at'] for Z in ok)},
                    take=dict(n=len(tk), ok=sum(t['out'] == 'ok' for t in tk), viol=sum(t['viol'] > 0 for t in tk), outs={o: sum(t['out'] == o for t in tk) for o in set(t['out'] for t in tk)}),
                    prof_viol=prof(viol), prof_ok=prof(ok))
    outs = {}
    for r in res:
        outs[r['out']] = outs.get(r['out'], 0) + 1
    colls = [dict(seed=r['seed'], turn=r['turn'], **c) for r in res for c in r['colls']]
    return dict(n=len(res), n_turn=sum(r['turn'] for r in res), outs=outs, stop_viol_eps=sum(r['stop_viol'] > 0 for r in res),
                post=grp(lambda Z: Z['post']), pre=grp(lambda Z: not Z['post']), colls=colls)


if __name__ == '__main__':
    fam, name, ckpt, held, s0, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    take = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    procs = int(os.environ.get('PROCS', 15))
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(job, [(fam, s, bool(held), name, ckpt, take) for s in range(s0, s0 + n)], chunksize=1)
    sm = summarize(res)
    print(json.dumps({k: v for k, v in sm.items() if k not in ('post', 'pre')}))
    for g in ('post', 'pre'):
        if sm[g]:
            print(g, json.dumps({k: v for k, v in sm[g].items() if not k.startswith('prof')}))
            for k in ('prof_viol', 'prof_ok'):
                print('  ', k)
                for b, x in sm[g][k].items():
                    print('     ', b, json.dumps(x))
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), fam=fam, name=name, ckpt=ckpt, held=held, seed0=s0, n=n, take=take,
                   seconds=round(time.time() - t0), summary=sm, per_seed=[{k: v for k, v in r.items() if k != 'zones'} | dict(zones=[{k: v for k, v in Z.items() if k != 'rows'} for Z in r['zones']]) for r in res],
                   rows_viol=[dict(seed=r['seed'], key=Z['key'], rows=Z['rows']) for r in res for Z in r['zones'] if Z['viol']]),
              open(f'diag/c11_{fam}_{name}_h{held}.json', 'w'), indent=1)
