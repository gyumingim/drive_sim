"""deep look at chain members at the end of a failing episode (diagnosis helper)."""
import json, sys, numpy as np, sim, scen, diag_e1
diag_e1._init()
import evalr1, evalint2
SL = {s[0]: s for s in evalr1.SLICES + evalint2.SLICES}

def run_to_end(sl, seed):
    _, fam, kind, what, s0, n, held, ctrl = SL[sl]
    sim.DEADZONE = 0.5
    if kind == 'scen':
        scen.UNS_CTRL13 = ctrl; mp = scen.BUILDERS[what](seed, held=held); w = scen.SWorld(mp, seed); plan = scen.expert_plan_s
    else:
        diag_e1._g['eval_maps'].DEFENSIVE = 1; w = diag_e1._g['eval_maps'].world(what, seed); plan = diag_e1._g['maps'].expert_plan_g
    while not w.step(plan(w)):
        pass
    return w, kind != 'scen'

def member(w, c, g):
    d = dict(id=c['id'], v=round(c['v'], 2), pers=c['pers'], route=getattr(c['r'], 'name', c['r'].id), s=round(c['s'], 1))
    if not g:
        z = c['r'].zone_at(c['s'] + scen.HL)
        zz = None
        for z in c['r'].zones:
            if c['s'] + scen.HL > z['commit'] + 0.5 or c['s'] > z['s1']: continue
            zz = z; break
        if zz:
            d['zone'] = dict(dline=round(zz['line'] - c['s'] - scen.HL, 1), prio=zz['prio'], stop=zz.get('stop'), fcfs=zz.get('fcfs'),
                             ok=(c['id'], zz['key']) in w.stopped_ok, tarr=w.t_arr.get(c['id']), lap=zz.get('lap'))
        d['gap'] = round(diag_e1.npc_gap(w, c, g), 2); d['gap_nozone'] = round(diag_e1.npc_gap(w, c, g, rude=True), 2)
    else:
        x = c['r'].next_crossing(c['s']); d['x'] = dict(turn=x['turn'], ain=x['ain'], dstop=round(x['s_stop'] - c['s'] - 2.25, 1), col=int(w.xcolor(x, w.lights())))
        d['gap'] = round(diag_e1.npc_gap(w, c, g), 2)
    return d

for a in sys.argv[1:]:
    sl, seed = a.split(':'); seed = int(seed)
    w, g = run_to_end(sl, seed)
    b = diag_e1.g_bind(w) if g else diag_e1.s_bind(w)
    print('##', sl, seed, 'ego s', round(w.ego['s'], 1), 'v', round(w.ego['v'], 2), 'route', getattr(w.route, 'name', ''), 'ego tarr', getattr(w, 't_arr', {}).get(0), 'bind', b.get('kind'), b.get('chain'))
    byid = {c['id']: c for c in w.cars}
    for cid in (b.get('chain') or []):
        if isinstance(cid, int) and cid in byid:
            print('   ', json.dumps(member(w, byid[cid], g), default=str))

def near(sl, seed, R=30):
    w, g = run_to_end(sl, seed)
    e = w.ego; print('### near', sl, seed, 'ego', round(e['x'],1), round(e['y'],1), 'v', e['v'], 'still?', 't', round(w.t,1))
    for c in w.cars:
        d = float(np.hypot(c['p'][0]-e['x'], c['p'][1]-e['y']))
        if d < R:
            m = member(w, c, g); m['d'] = round(d,1); m['xy'] = [round(float(c['p'][0]),1), round(float(c['p'][1]),1)]
            print('   ', json.dumps(m, default=str))
