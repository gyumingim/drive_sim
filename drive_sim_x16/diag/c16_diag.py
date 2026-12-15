"""cyc16 copy of cyc12 diag (+ CTRL16 all-way slice, + class hit_stopped_car / out_of_turn, zone kind). cyc12 diagnosis: at-fault car collisions at unsignalized intersections (uns) and after the turnaround (clo return path).
Diag seeds only (held=True): 72,000,000.. (never gate 9000xx/905xxx or finals 9001xx-9002xx/910xxx/920xxx/930xxx/940xxx).
python diag/c12_diag.py FAM NAME CKPT SEED0 N [PROCS]  -> diag/c12_FAM_NAME.json   (CKPT '' = expert drives)
Per step while a priority zone of the ego route is current (front <= commit+0.5): d = line - front, v, stop done,
expert view: blocked (perceived cars) / blocked_true (ALL cars, ground truth) / view ok, expert + student plan length.
For every at-fault car collision: the other car (perceived since?, rude?), the 'launch' step (last step before the collision
with v < 0.5 m/s inside the zone window, or None if the ego rolled through), expert hold/go at launch and in the last 3 s,
a class (enter_small_gap / no_yield / creep_box / unseen / other) and teacher takeover (expert drives from a re-simulated
copy of the same state) at launch and at 1.0 s / 0.5 s before the collision. Run from drive_sim_x12/."""
import sys, os, json, math, copy, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.getcwd())
import sim, scen
HELD = os.environ.get('HELD', '1') == '1'   # HELD=0 -> training-range maps (same seeds rule: diag seeds only)
CTRL = os.environ.get('CTRL16', '')   # cyc16: 'allstop' -> all-way slice (held=False + scen.UNS_CTRL13), like eval15 uns_aw
scen.UNS_CTRL13 = CTRL


def plen(wps):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], wps]), axis=0), axis=1).sum()) if len(wps) else 0.0


def cur_zone(w):
    if w.turn_pending or w.mode == 'man':
        return None
    r = w.route; front = w.ego['s'] + scen.HL
    for z in r.zones:
        if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
            return z
    return None


def expert_view(w, z):
    e = w.ego; r = w.route; s, v = e['s'], max(e['v'], 0.0)
    b = bool(w._blocked(r, s, v, 0, z))
    keep = w.perc_cars
    w.perc_cars = [dict(id=c['id'], p=c['p'], yaw=c['yaw'], v=c['v'], r=c['r'], s=c['s'], vis=1) for c in w.cars]
    try:
        bt = bool(w._blocked(r, s, v, 0, z))
    finally:
        w.perc_cars = keep
    vis = True
    if ('peek' in z or z.get('vis')) and z['line'] - (s + scen.HL) < 25:
        vis = bool(w._visible_ok(r, s, v, z))
    return b, bt, vis


_net = None


def load(ckpt):
    global _net
    if ckpt and _net is None:
        import torch
        from model import load_student
        torch.set_num_threads(1); _net = load_student(ckpt)
    return _net


def act_of(w, net):
    import student_s
    return student_s.plan_s(net, w) if net is not None else scen.expert_plan_s(w)


def takeover_from(fam, seed, net, T, ref_xy):
    """re-simulate the student episode to step T (deterministic), then the expert drives; returns outcome + fault"""
    import scen_eval
    w = scen.SWorld(scen.BUILDERS[fam](seed, held=HELD), seed)
    while w.step_i < T:
        if w.step(act_of(w, net)):
            return dict(T=T, out='ended_before', same=False)
    same = abs(w.ego['x'] - ref_xy[0]) < 1e-6 and abs(w.ego['y'] - ref_xy[1]) < 1e-6
    v0 = w.ego['v']
    while True:
        if w.step(scen.expert_plan_s(w)):
            break
    m = w.metrics()
    return dict(T=T, v0=round(v0, 2), out=scen_eval.outcome(m), fault=bool(m['coll_fault']), coll=bool(m['collision_car']), same=bool(same))


def job(args):
    fam, seed, name, ckpt = args
    import scen_eval
    sim.DEADZONE = 0.5
    net = load(ckpt)
    mp = scen.BUILDERS[fam](seed, held=HELD)
    w = scen.SWorld(mp, seed)
    rows = []; seen_t = {}; xy = {}
    while True:
        xy[w.step_i] = (w.ego['x'], w.ego['y'])
        z = cur_zone(w)
        a = act_of(w, net)
        for c in w.perc_cars:
            if c['vis'] == 1:
                seen_t.setdefault(c['id'], w.step_i)
        if z is not None and (z['line'] - (w.ego['s'] + scen.HL)) < 30 and (z.get('stop') or z.get('gap') or z.get('fcfs') or 'peek' in z or True):
            b, bt, vis = expert_view(w, z)
            we = a if net is None else scen.expert_plan_s(w)
            rows.append(dict(t=w.step_i, key=str(z['key']), post=w.rerouted == 'turn', d=round(z['line'] - (w.ego['s'] + scen.HL), 2),
                             dpeek=round(z['peek'] - (w.ego['s'] + scen.HL), 2) if 'peek' in z else None,
                             dcommit=round(z['commit'] - (w.ego['s'] + scen.HL), 2), v=round(w.ego['v'], 2),
                             sdone=int((0, z['key']) in w.stopped_ok) if z.get('stop') else -1, stop=bool(z.get('stop')),
                             gap=z.get('gap'), b=b, bt=bt, vis=vis, pe=round(plen(we), 2), ps=round(plen(a), 2) if net is not None else None))
        nev = len(w.events)
        done = w.step(a)
        if done:
            break
    m = w.metrics(); out = scen_eval.outcome(m)
    res = dict(seed=seed, out=out, fault=bool(m['coll_fault']), turn=w.rerouted == 'turn', tags=list(mp.tags), steps=w.step_i,
               events=[x for x in w.events if x['type'] != 'note'][-3:])
    cev = [x for x in w.events if x['type'] == 'collision_car']
    if cev and cev[0].get('fault') and net is not None or (cev and cev[0].get('fault')):
        Tc = cev[0]['t']; e = w.ego
        # the other car: nearest car to the ego at the end
        oc = min(w.cars, key=lambda c: math.hypot(c['p'][0] - e['x'], c['p'][1] - e['y'])) if w.cars else None
        oinfo = None
        if oc is not None:
            oinfo = dict(id=oc['id'], route=oc['r'].name, pers=oc['pers'], v=round(oc['v'], 2), seen_first=seen_t.get(oc['id']),
                         seen_s_before=None if seen_t.get(oc['id']) is None else round((Tc - seen_t[oc['id']]) * sim.DT, 1))
        zr = [r for r in rows if r['t'] <= Tc]
        last = zr[-1] if zr else None
        key = last['key'] if last else None
        zk = [r for r in zr if r['key'] == key]
        win = [r for r in zk if r['t'] >= Tc - 30]
        # launch: last step in this zone with v < 0.5 (ego was (nearly) stopped and then went)
        slow = [r for r in zk if abs(r['v']) < 0.5]
        launch = slow[-1] if slow else None
        e_hold_launch = None if launch is None else (launch['pe'] < 0.5)
        hold_win = sum(r['pe'] < 0.5 for r in win); go_stu = sum((r['ps'] or 0) > 1.0 for r in win)
        dis = [r for r in zk if r['pe'] < 0.5 and (r['ps'] or 0) > 1.0]
        first_dis = dis[0] if dis else None
        reason = None
        if first_dis:
            reason = 'stop' if (first_dis['stop'] and first_dis['sdone'] == 0) else ('gap' if first_dis['b'] else ('view' if not first_dis['vis'] else 'other'))
        fw = np.array([math.cos(e['yaw']), math.sin(e['yaw'])])
        lead = oc is not None and abs(oc['v']) < 0.5 and float((oc['p'] - np.array([e['x'], e['y']])) @ fw) > 1.0
        zfc = bool(last and any(z.get('fcfs') for z in w.route.zones if str(z['key']) == key))
        if lead and (first_dis is None or not first_dis['b']):
            cls = 'hit_stopped_car'   # cyc16: ran into a (nearly) stopped car ahead (lead / car standing in the box)
        elif oinfo and oinfo['seen_s_before'] is not None and oinfo['seen_s_before'] < 1.0 and not any(r['b'] for r in win):
            cls = 'unseen'
        elif first_dis is None:
            cls = 'other'          # the expert would have gone too (no hold-vs-go disagreement in this zone)
        elif reason == 'view' or (first_dis['dpeek'] is not None and first_dis['dpeek'] < 1.0 and abs(first_dis['v']) < 2.0 and reason != 'gap'):
            cls = 'creep_box'
        elif launch is not None:
            cls = 'out_of_turn' if zfc else 'enter_small_gap'  # ego was (nearly) stopped in the zone, then launched while the expert held
        else:
            cls = 'no_yield'        # ego never slowed below 0.5 m/s in the zone while the expert held
        T_list = sorted({x for x in ([launch['t']] if launch else []) + ([first_dis['t']] if first_dis else []) + [max(0, Tc - 10), max(0, Tc - 5)]})
        tk = [takeover_from(fam, seed, net, T, xy[T]) for T in T_list] if net is not None else []
        res['crash'] = dict(Tc=Tc, lead=bool(lead), fcfs=zfc, kind=[x for x in mp.tags if x in ('4방향 일시정지', '일시정지(부도로)', '비보호 좌회전', '우선도로')], other=oinfo, ego_v=round(e['v'], 2), route=w.route.name, zone=key, d_last=last['d'] if last else None,
                            dpeek_last=last['dpeek'] if last else None, dcommit_last=last['dcommit'] if last else None,
                            launch=launch, first_dis=first_dis, reason=reason, cls=cls, e_hold_launch=e_hold_launch,
                            hold_win=hold_win, go_stu=go_stu, n_win=len(win), blocked_true_not_perc=sum(r['bt'] and not r['b'] for r in win),
                            takeover=tk, tail=zk[-12:])
    return res


if __name__ == '__main__':
    fam, name, ckpt, s0, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    P = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    t0 = time.time()
    with Pool(P) as p:
        res = p.map(job, [(fam, s, name, ckpt) for s in range(s0, s0 + n)], chunksize=1)
    outs = {}
    for r in res:
        outs[r['out']] = outs.get(r['out'], 0) + 1
    cr = [r for r in res if 'crash' in r]
    cls = {}
    for r in cr:
        cls[r['crash']['cls']] = cls.get(r['crash']['cls'], 0) + 1
    tk = {}
    for r in cr:
        for t in r['crash']['takeover']:
            k = f"{'launch' if r['crash']['launch'] and t['T'] == r['crash']['launch']['t'] else ('Tc-1s' if t['T'] == r['crash']['Tc'] - 10 else ('Tc-0.5s' if t['T'] == r['crash']['Tc'] - 5 else 'first_dis'))}"
            tk.setdefault(k, {}); tk[k][t['out']] = tk[k].get(t['out'], 0) + 1
    summ = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_x16', ctrl16=CTRL, fam=fam, name=name, ckpt=ckpt, held=HELD, seed0=s0, n=n,
                outcomes=outs, n_fault_car=len(cr), classes=cls, takeover=tk, seconds=round(time.time() - t0, 1))
    print(json.dumps(summ, indent=1))
    json.dump(dict(summary=summ, res=res), open(f'diag/c16_{fam}_{name}.json', 'w'), indent=1, default=str)
