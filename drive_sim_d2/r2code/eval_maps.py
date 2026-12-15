"""Generalisation test on held-out road layouts (maps.py). No retraining. Expert + students on the same seeds per map,
same controller (dead zone 0.5), same metrics as eval.py. Writes data/maps/eval_maps.json and viewer files.
Usage: python eval_maps.py --students r1=data/student_r1.pt,r3=data/student_r3.pt [--n 50 --seed0 200000]"""
import argparse, json, os, time
import numpy as np
from multiprocessing import Pool
import sim, maps

KEYS = ['completed', 'progress', 'collision_car', 'collision_ped', 'coll_fault', 'coll_unavoid', 'red', 'off_route', 'timeout', 'avg_speed']
DEFENSIVE = 1


def world(name, seed):
    """'pers' = personality-heavy test set on the 4-way control layout; other names = maps.MAPS (no personalities)."""
    if name == 'pers':
        return maps.GWorld(maps.MAPS['ctrl'], seed, pmix=maps.PMIX_TEST, defensive=bool(DEFENSIVE))
    return maps.GWorld(maps.MAPS[name], seed, defensive=bool(DEFENSIVE))
TURN_KO = ['좌회전', '직진', '우회전']
_nets = {}


def where(w):
    """Where is the ego relative to its next junction: before stop line / at line / in box / after."""
    r = w.route; s = w.ego['s']; front = s + sim.CAR_L / 2
    x = r.next_crossing(s); k = r.crossings.index(x)
    if front < x['s_stop'] - 3:
        pos = 'approach'
    elif front < x['s_stop'] + 1.5:
        pos = 'stop line'
    elif s < x['s_box1']:
        pos = 'in box'
    else:
        pos = 'after box'
    col = w.lights()[x['ain']][1 if x['turn'] == 0 else 0]
    return dict(junction=k, turn=TURN_KO[x['turn']], pos=pos, light=['G', 'Y', 'R'][col], v=round(w.ego['v'], 2))


def run(args):
    name, seed, driver, ckpt, record, dfn = args
    global DEFENSIVE
    sim.DEADZONE = 0.5; DEFENSIVE = dfn
    if driver != 'expert' and driver not in _nets:
        import torch
        from model import load_student
        torch.set_num_threads(1); _nets[driver] = load_student(ckpt)
    w = world(name, seed); frames = []; ctx = None
    PC = {p: i for i, p in enumerate(maps.PERS_CAR)}; PP = {p: i for i, p in enumerate(maps.PERS_PED)}
    while True:
        wps = maps.expert_plan_g(w) if driver == 'expert' else maps.plan_g(_nets[driver], w)
        if record:
            e = w.ego
            cv = {c['id']: c['vis'] for c in w.perc_cars}; pv = {p['id']: p['vis'] for p in w.perc_peds}
            frames.append(dict(
                e=[round(e['x'], 2), round(e['y'], 2), round(e['yaw'], 3), round(e['v'], 2)],
                c=[[c['id'], round(float(c['p'][0]), 2), round(float(c['p'][1]), 2), round(c['yaw'], 3), cv.get(c['id'], 0), PC.get(c.get('pers', 'normal'), 0)] for c in w.cars],
                p=[[round(float(p['p'][0]), 2), round(float(p['p'][1]), 2), round(float(np.arctan2(p['vel'][1], p['vel'][0])), 2), pv.get(p['id'], 0), PP.get(p.get('pers', 'normal'), 0)] for p in w.peds],
                l=[list(x) for x in w.lights()],
                w=sim.to_world(wps, e['x'], e['y'], e['yaw']).round(2).tolist()))
        n_ev = len(w.events)
        done = w.step(wps)
        if ctx is None and len(w.events) > n_ev:
            ev = w.events[-1]
            ctx = dict(event=ev['type'], why=ev.get('why'), other=ev.get('other'), **where(w))
        if done:
            break
    m = w.metrics()
    if ctx is None and m['timeout']:
        ctx = dict(event='timeout', **where(w))
    tags = [TURN_KO[t] for t in w.route.turns]
    if w.saw_red:
        tags.append('빨간불')
    if (w.jay is not None and w.jay['done']) or w.min_ped_dist < 8:
        tags.append('보행자')
    tags += [maps.PERS_KO[k] for k in sorted(w.near) if k in maps.PERS_KO and maps.PERS_KO[k] not in tags]
    if w.ambush:
        tags.append('위험 상황: ' + maps.PERS_KO.get(w.ambush, w.ambush))
    ep = dict(seed=seed, route=w.route.id, turn=w.route.turn, tags=tags, metrics=m, events=w.events,
              goal=w.route.pos(w.route.s_goal).round(2).tolist(), frames=frames) if record else None
    return dict(map=name, seed=seed, driver=driver, m=m, ctx=ctx, tags=tags, ep=ep)


def failed(m, mexp):
    return bool(m['collision_car'] or m['collision_ped'] or m['red'] or m['off_route'] or (m['timeout'] and mexp['completed']))


def label(nm):
    return '성격 많은 시험 (4갈래, 위험 상황 90%)' if nm == 'pers' else maps.MAPS[nm].label


def gmap_static(mp):
    """Geometry for the viewer (generic maps)."""
    apps = []
    for a in mp.A:
        J = mp.J[a.j]; far = a.length / 2 + 0.5 if a.partner is not None else a.length
        d = np.arange(J['H'], far + 0.01, 2.0)
        apps.append(dict(j=a.j, cl=[a.cl(q).round(2).tolist() for q in d], d=d.round(2).tolist(),
                         t=[a.tan(q).round(4).tolist() for q in d], lo=a.lo, half=a.road_half, pocket=a.pocket, taper=a.taper,
                         H=J['H'], stop_d=J['stop_d'], cw_c=J['cw_c'], link=a.partner is not None))
    juncs = []
    for J in mp.J:   # box polygon: road-edge corners between neighbouring arms (sorted by angle)
        arms = sorted(J['apps'], key=lambda a: a.phi % (2 * np.pi)); poly = []
        for a in arms:
            t = a.tan(J['H']); n = np.array([-t[1], t[0]])
            poly += [(a.cl(J['H']) - a.road_half * n).round(2).tolist(), (a.cl(J['H']) + a.road_half * n).round(2).tolist()]
        juncs.append(dict(c=J['c'].tolist(), H=J['H'], poly=poly))
    return dict(generic=True, name=mp.name, label=mp.label, note=mp.note, apps=apps, junctions=juncs)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', default='ctrl,tee,skew,narrow,double,curve')
    ap.add_argument('--students', default='r1=data/student_r1.pt,r3=data/student_r3.pt')
    ap.add_argument('--viewer_student', default='r3')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--seed0', type=int, default=200000)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--export', type=int, default=1)
    ap.add_argument('--defensive', type=int, default=1, help='defensive expert extras (r4); 0 = baseline expert')
    ap.add_argument('--out', default='data/maps/eval_maps.json')
    a = ap.parse_args()
    t0 = time.time()
    names = a.maps.split(','); studs = dict(x.split('=') for x in a.students.split(','))
    seeds = list(range(a.seed0, a.seed0 + a.n))
    sd = {nm: (list(range(300000, 300000 + 2 * a.n)) if nm == 'pers' else seeds) for nm in names}   # pers: 2x seeds
    jobs = [(nm, s, 'expert', None, False, a.defensive) for nm in names for s in sd[nm]] + \
           [(nm, s, k, v, False, a.defensive) for k, v in studs.items() for nm in names for s in sd[nm]]
    with Pool(a.procs) as p:
        res = p.map(run, jobs, chunksize=2)
    R = {(r['map'], r['driver'], r['seed']): r for r in res}
    drivers = ['expert'] + list(studs)
    table, modes = {}, {}
    for nm in names:
        table[nm] = {d: {k: round(float(np.mean([R[(nm, d, s)]['m'][k] for s in sd[nm]])), 4) for k in KEYS} for d in drivers}
        modes[nm] = {d: [dict(seed=s, **R[(nm, d, s)]['ctx']) for s in sd[nm]
                         if R[(nm, d, s)]['ctx'] and (d == 'expert' or failed(R[(nm, d, s)]['m'], R[(nm, 'expert', s)]['m']))]
                     for d in drivers}
        print(nm, json.dumps({d: {k: table[nm][d][k] for k in ('completed', 'collision_car', 'collision_ped', 'coll_fault', 'coll_unavoid', 'red', 'off_route', 'timeout')}
                              for d in drivers}), flush=True)
    os.makedirs('data/maps', exist_ok=True)
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seeds={nm: [sd[nm][0], sd[nm][-1]] for nm in names}, students=studs, deadzone=0.5,
               defensive_expert=bool(a.defensive), pmix_test=maps.PMIX_TEST,
               perception=dict(on=sim.PERCEPTION, range=sim.PERC_RANGE, memory_s=sim.MEMORY_S),
               maps={nm: dict(label=label(nm), note=maps.MAPS['ctrl' if nm == 'pers' else nm].note) for nm in names}, metrics=table, failure_context=modes,
               per_seed={nm: [dict(seed=s, **{d: R[(nm, d, s)]['m'] for d in drivers}) for s in sd[nm]] for nm in names})
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'eval {time.time() - t0:.0f}s', flush=True)
    if not a.export:
        raise SystemExit
    vs = a.viewer_student; ck = studs[vs]
    chosen = {}
    for nm in names:
        if nm == 'ctrl':
            continue
        S_ = sd[nm]; cmp_ = [k for k in studs if k != vs][:1]
        f = [s for s in S_ if failed(R[(nm, vs, s)]['m'], R[(nm, 'expert', s)]['m'])][:3]
        f1 = [s for s in S_ if cmp_ and failed(R[(nm, cmp_[0], s)]['m'], R[(nm, 'expert', s)]['m']) and s not in f][:1]
        ok = [s for s in S_ if s not in f + f1][:3]
        chosen[nm] = ok + f + f1
    with Pool(a.procs) as p:
        recs = p.map(run, [(nm, s, d, c, True, a.defensive) for nm, ss in chosen.items() for s in ss for d, c in (('expert', None), (vs, ck))])
    mlist = []
    for nm, ss in chosen.items():
        os.makedirs(f'data/maps/{nm}', exist_ok=True); idx = []
        for s in ss:
            e = next(r for r in recs if r['map'] == nm and r['seed'] == s and r['driver'] == 'expert')
            st = next(r for r in recs if r['map'] == nm and r['seed'] == s and r['driver'] == vs)
            tags = list(e['tags'])
            if failed(st['m'], e['m']):
                tags.append('실패')
            for k_ in studs:
                if k_ != vs and failed(R[(nm, k_, s)]['m'], R[(nm, 'expert', s)]['m']):
                    tags.append(f'{k_} 실패')
            json.dump(dict(expert=e['ep'], student=st['ep']), open(f'data/maps/{nm}/ep_{s}.json', 'w', encoding='utf-8'),
                      ensure_ascii=False, separators=(',', ':'))
            idx.append(dict(seed=s, tags=tags, file=f'data/maps/{nm}/ep_{s}.json', drivers=['expert', 'student'],
                            metrics={d: {k: r['m'][k] for k in KEYS + ['steps']} for d, r in (('expert', e), ('student', st))}))
        gm = gmap_static(maps.MAPS['ctrl' if nm == 'pers' else nm]); gm['label'] = label(nm); gm['name'] = nm
        json.dump(dict(created=out['created'], eval_seeds=out['seeds'][nm], student_tag=vs, ckpt=ck, map=gm, pers_names=maps.PERS_CAR, ped_pers_names=maps.PERS_PED,
                       metrics=table[nm], episodes=idx), open(f'data/maps/{nm}/index.json', 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        mlist.append(dict(name=nm, label=label(nm), file=f'data/maps/{nm}/index.json'))
    json.dump(dict(created=out['created'], maps=mlist), open('data/maps/list.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('exported', {k: v for k, v in chosen.items()}, f'{time.time() - t0:.0f}s')
