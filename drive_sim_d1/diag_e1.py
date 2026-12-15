"""e1 STEP 1: diagnose EVERY expert failure on EVAL-R1 + INT-2 (re-run with tracing; read-only analysis, no sim change).
python diag_e1.py --suite evalr1|int2|dev --procs 12 [--src data json] -> diag/e1_fail_<suite>.json
Per failing episode: outcome, final-state 'binding constraint' of the ego (what keeps it from moving: car / zone(car) / stop sign /
visibility / ped / light / static), whether the culprit car is itself waiting for the ego (mutual yield = deadlock), and for
collisions the geometry (other agent, speeds, relative position, priority, rule-breaking)."""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NIGHT_DIR = os.path.abspath(os.path.join(HERE, '..', 'drive_sim', 'night'))
import sim, scen, scen_eval

_g = {}


def _init():
    sys.path.insert(0, NIGHT_DIR)
    import unseen, eval_maps, maps, night_eval
    unseen.register()
    _g.update(eval_maps=eval_maps, maps=maps, night_eval=night_eval)


def gmin(obs):
    return min([o[0] for o in obs], default=99.0)


# ------------------------------------------------------------------ SWorld (scenario families)
def s_ego_obs(w, rude=False):
    e = w.ego
    return w.obstacles_s(w.route, e['s'], max(e['v'], 0.0), 0, rude=rude)[0]


def s_zone(w):
    r = w.route; front = w.ego['s'] + scen.HL
    for z in r.zones:
        if front > z['commit'] + 0.5 or w.ego['s'] > z['s1']:
            continue
        if z['line'] - front > 60:
            return None
        return z
    return None


def s_npc_gap(w, c, no_ego=False, drop=None):
    saved_e, saved_c = w.ego, w.cars
    try:
        if no_ego:
            w.ego = None
        if drop is not None:
            w.cars = [x for x in w.cars if x['id'] != drop or x is c]
        return gmin(w.obstacles_s(c['r'], c['s'], c['v'], c['id'], rude=c['pers'] == 'rude')[0])
    finally:
        w.ego, w.cars = saved_e, saved_c


def s_bind(w):
    if w.mode != 'drive':
        return dict(kind='maneuver')
    e = w.ego; full = gmin(s_ego_obs(w)); nz = gmin(s_ego_obs(w, rude=True))
    out = dict(gap=round(full, 2))
    pc = w.perc_cars
    if full < nz - 0.05:
        z = s_zone(w)
        out['kind'] = 'zone'
        if z is None:
            return out
        out['zone'] = dict(prio=z['prio'], stop=bool(z.get('stop')), fcfs=bool(z.get('fcfs')), gap=z.get('gap'),
                           d_line=round(z['line'] - (e['s'] + scen.HL), 2))
        if z.get('stop') and (0, z['key']) not in w.stopped_ok and e['s'] + scen.HL < z['line'] + 1.0:
            out['kind'] = 'stop_sign'; return out
        blocked = w._blocked(w.route, e['s'], max(e['v'], 0), 0, z)
        if not blocked:
            out['kind'] = 'zone_visibility'; return out
        cul = []
        for c in pc:
            w.perc_cars = [x for x in pc if x['id'] != c['id']]
            try:
                if not w._blocked(w.route, e['s'], max(e['v'], 0), 0, z):
                    cul.append(c['id'])
            finally:
                w.perc_cars = pc
        out['kind'] = 'zone_car' if cul else 'zone_multi'
        out['cul'] = cul
    else:
        cul = []
        for c in pc:
            w.perc_cars = [x for x in pc if x['id'] != c['id']]
            try:
                if gmin(s_ego_obs(w, rude=True)) > full + 0.05:
                    cul.append(c['id'])
            finally:
                w.perc_cars = pc
        if cul:
            out['kind'] = 'car'; out['cul'] = cul
        else:
            pp = w.perc_peds; w.perc_peds = []
            try:
                g2 = gmin(s_ego_obs(w, rude=True))
            finally:
                w.perc_peds = pp
            out['kind'] = 'ped' if g2 > full + 0.05 else ('static' if full < 40 else 'free')
    # culprit analysis: is the culprit stopped, and is it waiting for the ego (mutual) ?
    if out.get('cul'):
        byid = {c['id']: c for c in w.cars}
        info = []
        for cid in out['cul'][:3]:
            c = byid.get(cid)
            if c is None:
                info.append(dict(id=cid, gone=True)); continue
            g = s_npc_gap(w, c); g_ne = s_npc_gap(w, c, no_ego=True)
            zc = c['r'].zone_at(c['s'] + scen.HL)
            info.append(dict(id=cid, v=round(c['v'], 2), pers=c['pers'], route=c['r'].name, gap=round(g, 2), gap_no_ego=round(g_ne, 2),
                             waits_for_ego=bool(g_ne > g + 0.5 and c['v'] < 0.3),
                             dist=round(float(np.hypot(c['p'][0] - e['x'], c['p'][1] - e['y'])), 1)))
        out['cul_info'] = info
        out['mutual'] = any(x.get('waits_for_ego') for x in info)
        out['chain'] = chain(w, out['cul'][0], False)
    return out



def npc_gap(w, c, gworld, no_ego=False, drop=None, rude=None):
    saved_e, saved_c = w.ego, w.cars
    try:
        if no_ego:
            w.ego = None
        if drop is not None:
            w.cars = [x for x in w.cars if x['id'] != drop or x is c]
        if gworld:
            return gmin(w.obstacles(c['r'], c['s'], c['v'], c['id'], w.lights()))
        rd = (c['pers'] == 'rude') if rude is None else rude
        return gmin(w.obstacles_s(c['r'], c['s'], c['v'], c['id'], rude=rd)[0])
    finally:
        w.ego, w.cars = saved_e, saved_c


def chain(w, cid, gworld, depth=8):
    """Follow 'who is car X waiting for' from the ego's culprit: ends at 'ego' (circular wait incl. the ego = deadlock),
    a repeated car (gridlock among NPCs), 'zone' (its own yield rule, no single culprit), 'ped', 'free' (moving / nothing)."""
    byid = {c['id']: c for c in w.cars}; seq = []
    while len(seq) < depth:
        c = byid.get(cid)
        if c is None:
            seq.append('gone'); break
        seq.append(cid)
        if c['v'] > 0.3:
            seq.append('moving'); break
        g = npc_gap(w, c, gworld)
        if g > 30:
            seq.append('free'); break
        if npc_gap(w, c, gworld, no_ego=True) > g + 0.5:
            seq.append('ego'); break
        nxt = None
        P = c['p']
        for o in w.cars:
            if o is c or np.hypot(o['p'][0] - P[0], o['p'][1] - P[1]) > 45:
                continue
            if npc_gap(w, c, gworld, drop=o['id']) > g + 0.5:
                nxt = o['id']; break
        if nxt is None:
            if not gworld and npc_gap(w, c, gworld, rude=True) > g + 0.5:
                seq.append('zone')
            else:
                seq.append('other')
            break
        if nxt in seq:
            seq.append(f'loop:{nxt}'); break
        cid = nxt
    return seq

# ------------------------------------------------------------------ GWorld (signal maps / unseen Y, 5-way)
def g_ego_obs(w):
    e = w.ego
    return w.obstacles(w.route, e['s'], e['v'], 0, w.lights())


def g_bind(w):
    maps = _g['maps']; e = w.ego; full = gmin(g_ego_obs(w)); out = dict(gap=round(full, 2))
    pc, pp = w.perc_cars, w.perc_peds
    cul = []
    for c in pc:
        w.perc_cars = [x for x in pc if x['id'] != c['id']]
        try:
            if gmin(g_ego_obs(w)) > full + 0.05:
                cul.append(c['id'])
        finally:
            w.perc_cars = pc
    x = w.route.next_crossing(e['s']); L = w.lights(); col = w.xcolor(x, L)
    out['light'] = ['G', 'Y', 'R'][col]; out['turn'] = x['turn']; out['d_stop'] = round(x['s_stop'] - (e['s'] + sim.CAR_L / 2), 2)
    if cul:
        out['kind'] = 'car'; out['cul'] = cul
        byid = {c['id']: c for c in w.cars}; info = []
        for cid in cul[:3]:
            c = byid.get(cid)
            if c is None:
                info.append(dict(id=cid, gone=True)); continue
            g = gmin(w.obstacles(c['r'], c['s'], c['v'], c['id'], L))
            se = w.ego; w.ego = None
            try:
                g_ne = gmin(w.obstacles(c['r'], c['s'], c['v'], c['id'], L))
            finally:
                w.ego = se
            info.append(dict(id=cid, v=round(c['v'], 2), pers=c['pers'], gap=round(g, 2), gap_no_ego=round(g_ne, 2),
                             waits_for_ego=bool(g_ne > g + 0.5 and c['v'] < 0.3), dist=round(float(np.hypot(c['p'][0] - e['x'], c['p'][1] - e['y'])), 1)))
        out['cul_info'] = info; out['mutual'] = any(i.get('waits_for_ego') for i in info)
        out['chain'] = chain(w, cul[0], True)
        return out
    w.perc_peds = []
    try:
        g2 = gmin(g_ego_obs(w))
    finally:
        w.perc_peds = pp
    if g2 > full + 0.05:
        out['kind'] = 'ped'; return out
    if full < 40:
        out['kind'] = 'light' if col != sim.GREEN else ('left_busy' if x['turn'] == 0 else 'other')
        if col == sim.GREEN and x['turn'] == 0:
            out['busy'] = bool(x['opp'] is not None and w._busy(x, 0, L[x['opp']][0]))
    else:
        out['kind'] = 'free'
    return out


# ------------------------------------------------------------------ collision geometry
def coll_geom(w, ev, gworld):
    e = w.ego; fw = np.array([math.cos(e['yaw']), math.sin(e['yaw'])]); lf = np.array([-fw[1], fw[0]]); P = np.array([e['x'], e['y']])
    out = dict(type=ev['type'], fault=ev.get('fault'), why=ev.get('why'), ego_v=round(e['v'], 2),
               ego_v_prev=round(w.hist[-2][2], 2) if len(w.hist) > 1 else None)
    if ev['type'] == 'collision_car':
        ec = scen.car_circles(e['x'], e['y'], e['yaw']) if not gworld else sim.car_circles(e['x'], e['y'], e['yaw'])
        best = None
        for c in w.cars:
            d = np.min(np.linalg.norm(ec[:, None] - sim.car_circles(c['p'][0], c['p'][1], c['yaw'])[None], axis=2))
            if best is None or d < best[0]:
                best = (d, c)
        if best:
            c = best[1]; rel = c['p'] - P
            out.update(o_v=round(c['v'], 2), o_pers=c.get('pers'), o_lon=round(float(rel @ fw), 2), o_lat=round(float(rel @ lf), 2),
                       o_dyaw=round(float(sim.wrap(c['yaw'] - e['yaw'])), 2), o_route=getattr(c['r'], 'name', None) or getattr(c['r'], 'id', None),
                       o_viol=c.get('viol_t') is not None, o_amb=bool(c.get('amb')))
            if not gworld:
                out['ego_prio'] = int(w.route.prio_at(e['s'] + scen.HL)); out['o_prio'] = int(c['r'].prio_at(c['s'] + scen.HL))
                ze = w.route.zone_at(e['s'] + scen.HL); zo = c['r'].zone_at(c['s'] + scen.HL)
                out['ego_zone'] = None if ze is None else dict(prio=ze['prio'], stop=bool(ze.get('stop')), fcfs=bool(ze.get('fcfs')))
                out['o_zone'] = None if zo is None else dict(prio=zo['prio'], stop=bool(zo.get('stop')), fcfs=bool(zo.get('fcfs')),
                                                              stopped_ok=(c['id'], zo['key']) in w.stopped_ok)
                cf = w.mp.conf(w.route, c['r'])
                out['conf'] = [dict(kind=k['kind'], a0=round(k['a0'], 1), a1=round(k['a1'], 1), b0=round(k['b0'], 1), b1=round(k['b1'], 1)) for k in cf][:4]
                out['ego_s'] = round(e['s'], 1); out['o_s'] = round(c['s'], 1)
            else:
                xe = w.route.next_crossing(e['s']); xo = c['r'].next_crossing(c['s'])
                out.update(ego_x=dict(ain=xe['ain'], aout=xe['aout'], turn=xe['turn'], opp=xe['opp']),
                           o_x=dict(ain=xo['ain'], aout=xo['aout'], turn=xo['turn'], opp=xo['opp']),
                           lights=[list(map(int, q)) for q in w.lights()])
    elif ev['type'] == 'collision_ped':
        best = min(w.peds, key=lambda p: float(np.min(np.linalg.norm(sim.car_circles(e['x'], e['y'], e['yaw']) - p['p'], axis=1))), default=None)
        if best is not None:
            rel = best['p'] - P
            out.update(p_lon=round(float(rel @ fw), 2), p_lat=round(float(rel @ lf), 2), p_wait=round(float(best.get('wait', 0.0)), 1),
                       p_paused=bool(best.get('paused')), p_dash=bool(best.get('dash') or best.get('pers') == 'dash'),
                       p_vel_lon=round(float(best['vel'] @ fw), 2), p_vel_lat=round(float(best['vel'] @ lf), 2))
            # how long the ego had been standing still before the hit
            st = 0.0
            for (_, _, v) in reversed(w.hist):
                if abs(v) < 0.1:
                    st += sim.DT
                else:
                    break
            out['ego_still_s'] = round(st, 1)
            # is the ego body on a crosswalk ?
            cws = getattr(w.mp, 'crosswalks', None)
            if cws:
                on = False
                for cw in cws:
                    c0 = np.asarray(cw['c']); al = np.asarray(cw['along'])
                    for q in sim.car_circles(e['x'], e['y'], e['yaw']):
                        rq = q - c0
                        if abs(rq @ al) < cw['half'] and abs(rq @ np.array([-al[1], al[0]])) < 1.5 + 0.95:
                            on = True
                out['ego_on_crosswalk'] = on
    return out


def run_one(a):
    sl, kind, what, seed, held, ctrl = a
    t0 = time.time()
    sim.DEADZONE = 0.5
    gworld = kind != 'scen'
    if kind == 'gmap':   # e1 DEV: procedural training maps / training-range signalised Y, 5-way
        import dev_maps
        mp = _g['maps'].random_map(seed) if what == 'rand' else dev_maps.make_y5(seed)
        w = _g['maps'].GWorld(mp, seed, defensive=True); plan = _g['maps'].expert_plan_g; bind = g_bind
    elif gworld:
        _g['eval_maps'].DEFENSIVE = 1
        w = _g['eval_maps'].world(what, seed); plan = _g['maps'].expert_plan_g; bind = g_bind
    else:
        scen.UNS_CTRL13 = ctrl
        mp = scen.BUILDERS[what](seed, held=held); w = scen.SWorld(mp, seed); plan = scen.expert_plan_s; bind = s_bind
    still = 0; stop_bind = None; stop_t = None; plens = []; n_stops = 0
    try:
        while True:
            wps = plan(w)
            plens.append(float(np.linalg.norm(wps[-1])))
            n_ev = len(w.events)
            done = w.step(wps)
            v = abs(w.ego['v'])
            if v < 0.3:
                still += 1
                if still == 20:   # standing 2 s: record why (first moment of each standstill; the last one is kept)
                    stop_bind = bind(w); stop_t = round(w.t, 1); n_stops += 1
            else:
                still = 0
            new = [x for x in w.events[n_ev:] if x['type'] in ('collision_car', 'collision_ped', 'collision_obj', 'off_route', 'stop_viol', 'red')]
            coll = None
            if new and new[0]['type'].startswith('collision'):
                coll = coll_geom(w, new[0], gworld)
            if done:
                break
        m = w.metrics()
        if gworld:
            out = _g['night_eval'].outcome({k: (float(m[k]) if k in m else None) for k in _g['night_eval'].KEEP} | dict(coll_fault=float(m.get('coll_fault', 0))))
        else:
            out = scen_eval.outcome(m)
        row = dict(slice=sl, seed=seed, kind=kind, what=what, held=held, ctrl=ctrl, out=out, steps=int(m['steps']), progress=round(float(m.get('progress', 0)), 3),
                   s=round(w.ego['s'], 1), v=round(w.ego['v'], 2), still_s=round(still * sim.DT, 1), n_stops=n_stops,
                   mode=getattr(w, 'mode', 'drive'), events=[x for x in w.events if x['type'] != 'note'][-3:], sec=round(time.time() - t0, 1))
        if out == 'timeout':
            row['end_bind'] = bind(w)
            row['stop_bind'] = stop_bind; row['stop_t'] = stop_t
            row['plan_last'] = round(float(np.mean(plens[-20:])), 2)
        if coll is not None:
            row['coll'] = coll
        if not gworld:
            row['params'] = w.mp.params; row['tags'] = w.mp.tags
            if what == 'clo':
                row['rerouted'] = w.rerouted
        else:
            row['tags'] = [str(w.route.turns)]
        return row
    finally:
        if not gworld:
            scen.UNS_CTRL13 = ''


def failing(src_json, slices):
    d = json.load(open(src_json, encoding='utf-8'))
    out = []
    SL = {s[0]: s for s in slices}
    for sl, v in d['sets'].items():
        _, fam, kind, what, s0, n, held, ctrl = SL[sl]
        for r in v['per_seed']:
            if r['out'] != 'ok':
                out.append((sl, kind, what, r['seed'], held, ctrl, r['out']))
    return out, d['created']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--src', default=''); ap.add_argument('--all', type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    import evalr1, evalint2
    SLC = dict(evalr1=evalr1.SLICES, int2=evalint2.SLICES)[a.suite]
    src = a.src or dict(evalr1='../drive_sim_rl2/data/eval_s/expert_evalr1.json', int2='../drive_sim_rl2/data/eval_s/expert_int2.json')[a.suite]
    fl, created = failing(src, SLC)
    jobs = [x[:6] for x in fl]; ref = {(x[0], x[3]): x[6] for x in fl}
    rows = []
    with Pool(a.procs, initializer=_init) as p:
        for k, r in enumerate(p.imap_unordered(run_one, jobs, chunksize=1)):
            r['ref_out'] = ref[(r['slice'], r['seed'])]; rows.append(r)
            if (k + 1) % 50 == 0:
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    rows.sort(key=lambda r: (r['slice'], r['seed']))
    mism = [(r['slice'], r['seed'], r['ref_out'], r['out']) for r in rows if r['out'] != r['ref_out']]
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), suite=a.suite, inputs=dict(src=src, src_created=created, code='drive_sim_e1 (copy of r2 sim)'),
               flags={k: getattr(scen, k) for k in dir(scen) if k.startswith('EXPERT_FIX') or k in ('CTRL_FIX9', 'EXPERT_A10')} | {'maps.' + k: v for k, v in os.environ.items() if k.startswith('EXPERT_FIX_E1')},
               n=len(rows), rerun_mismatch=mism, rows=rows, seconds=round(time.time() - t0))
    json.dump(out, open(f'diag/e1_fail_{a.suite}.json', 'w', encoding='utf-8'), ensure_ascii=False, default=str)
    print('DIAG', a.suite, len(rows), 'mismatch', len(mism), f'{time.time() - t0:.0f}s', flush=True)
