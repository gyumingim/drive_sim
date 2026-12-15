"""Scenario-browser export for the viewer (no training, no sim/expert changes).
Catalog = every evaluated seed (original map 100 seeds from eval_r3/eval_r4; held-out roads + personality set from
data/maps/eval_maps.json) with the outcome per driver (expert / r3 / r4) and its scenario type.
A subset of seeds per map is re-recorded with all three drivers (same seeds -> same metrics as the evals) + event markers.
Output: data/ui/catalog.json, data/ui/ep_<map>_<seed>.json"""
import json, os, time, math
import numpy as np
from multiprocessing import Pool
import sim, maps

DRV = {'expert': None, 'r3': 'data/student_r3.pt', 'r4': 'data/student_r4.pt'}
MAPS_UI = [('orig', '원래 교차로'), ('tee', 'T자'), ('curve', '굽은 길'), ('double', '교차로 2개'), ('skew', '기울어진'),
           ('narrow', '좁은 차로'), ('pers', '성격 많은')]
SCEN_KO = {'cutin': '끼어들기', 'redrun': '신호위반차', 'distr': '급정거차', 'dash': '무단횡단', 'jay': '무단횡단', None: '일반'}
CAP = {'pers': 28, 'orig': 14}
_nets = {}


def world(mname, seed):
    if mname == 'orig':
        return sim.World(seed)
    if mname == 'pers':
        return maps.GWorld(maps.MAPS['ctrl'], seed, pmix=maps.PMIX_TEST, defensive=True)
    return maps.GWorld(maps.MAPS[mname], seed, defensive=True)


def scen_of(args):
    mname, seed = args
    w = world(mname, seed)
    amb = getattr(w, 'ambush', None)
    if amb:
        return amb
    return 'jay' if w.jay is not None else None


def outcome(m, orig=False):
    if m['collision_car'] or m['collision_ped']:
        if orig:
            return 'fault'
        return 'fault' if m.get('coll_fault') else 'unavoid'
    if m['off_route']:
        return 'off'
    if m['red']:
        return 'red'
    if m['timeout'] or not m['completed']:
        return 'timeout'
    return 'ok'


def plan(w, mname, drv):
    if drv == 'expert':
        return sim.expert_plan(w) if mname == 'orig' else maps.expert_plan_g(w)
    if drv not in _nets:
        import torch
        from model import load_student
        torch.set_num_threads(1); _nets[drv] = load_student(DRV[drv])
    if mname == 'orig':
        from model import plan_for
        return plan_for(_nets[drv], w)
    return maps.plan_g(_nets[drv], w)


def record(args):
    mname, seed, drv = args
    sim.DEADZONE = 0.5
    w = world(mname, seed)
    PC = {p: i for i, p in enumerate(maps.PERS_CAR)}; PP = {p: i for i, p in enumerate(maps.PERS_PED)}
    frames, marks = [], []
    jay0 = w.jay is not None and w.jay['done']; amb0 = getattr(w, 'amb_done', False); seen_brake = set()
    while True:
        wps = plan(w, mname, drv)
        e = w.ego
        cv = {c['id']: c['vis'] for c in w.perc_cars}; pv = {p['id']: p['vis'] for p in w.perc_peds}
        frames.append(dict(
            e=[round(e['x'], 2), round(e['y'], 2), round(e['yaw'], 3), round(e['v'], 2)],
            c=[[c['id'], round(float(c['p'][0]), 2), round(float(c['p'][1]), 2), round(c['yaw'], 3), cv.get(c['id'], 0), PC.get(c.get('pers', 'normal'), 0)] for c in w.cars],
            p=[[round(float(p['p'][0]), 2), round(float(p['p'][1]), 2), round(float(np.arctan2(p['vel'][1], p['vel'][0])), 2), pv.get(p['id'], 0), PP.get(p.get('pers', 'normal'), 0)] for p in w.peds],
            l=[list(x) for x in w.lights()],
            w=sim.to_world(wps, e['x'], e['y'], e['yaw']).round(2).tolist()))
        done = w.step(wps)
        t = w.step_i
        # scripted danger appears (record-only observation of the world; behaviour unchanged)
        if w.jay is not None and w.jay['done'] and not jay0:
            jay0 = True; marks.append(dict(t=t, kind='danger', label='무단횡단 보행자 등장' if w.jay.get('dash') else '보행자 무단횡단 시작'))
        if getattr(w, 'amb_done', False) and not amb0:
            amb0 = True
            if any(c.get('amb') for c in w.cars):
                marks.append(dict(t=t, kind='danger', label={'redrun': '신호위반차 등장', 'cutin': '끼어들 차 등장', 'distr': '앞차(급정거) 등장'}.get(w.ambush, '위험 등장')))
        for c in w.cars:
            if c.get('amb') and c.get('pers') == 'distr' and c.get('viol_t') is not None and c['id'] not in seen_brake:
                seen_brake.add(c['id']); marks.append(dict(t=t, kind='danger2', label='앞차 급정거'))
            if c.get('amb') and c.get('pers') == 'cutin' and c.get('viol_t') is not None and c['id'] not in seen_brake:
                seen_brake.add(c['id']); marks.append(dict(t=t, kind='danger2', label='끼어들기 시작'))
            if c.get('amb') and c.get('pers') == 'redrun' and c.get('ran_red') and c['id'] not in seen_brake:
                seen_brake.add(c['id']); marks.append(dict(t=t, kind='danger2', label='빨간불에 진입'))
        if done:
            break
    m = w.metrics()
    v = np.array([f['e'][3] for f in frames]); acc = np.diff(v) / sim.DT
    hard = np.where(acc < -3.0)[0]; last = -99
    for i in hard:   # onsets of hard braking (>3 m/s^2), at most 4
        if i - last > 15:
            marks.append(dict(t=int(i + 1), kind='brake', label='급제동'))
        last = i
    marks = [k for k in marks if k['kind'] != 'brake'] + [k for k in marks if k['kind'] == 'brake'][:4]
    for ev in w.events:
        lab = {'collision_car': '충돌', 'collision_ped': '보행자 충돌', 'red': '신호 위반', 'off_route': '경로 이탈'}.get(ev['type'], ev['type'])
        if ev.get('fault') is not None:
            lab += ' (자차 과실)' if ev['fault'] else ' (피할 수 없음)'
        marks.append(dict(t=ev['t'], kind='bad', label=lab))
    r = w.route
    ep = dict(metrics={k: m[k] for k in m}, events=w.events, goal=r.pos(r.s_goal).round(2).tolist(), frames=frames, marks=sorted(marks, key=lambda k: k['t']),
              turns=list(getattr(r, 'turns', (r.turn,))))
    return mname, seed, drv, ep


def gstatic(mname):
    if mname == 'orig':
        return json.load(open('data/index.json', encoding='utf-8'))['map']
    from eval_maps import gmap_static
    return gmap_static(maps.MAPS['ctrl' if mname == 'pers' else mname])


if __name__ == '__main__':
    t0 = time.time()
    E = json.load(open('data/maps/eval_maps.json', encoding='utf-8'))
    O3 = {r['seed']: r for r in json.load(open('data/eval_r3.json', encoding='utf-8'))['per_seed']}
    O4 = {r['seed']: r for r in json.load(open('data/eval_r4.json', encoding='utf-8'))['per_seed']}
    rows = []
    for s in sorted(O3):
        rows.append(dict(map='orig', seed=s, m=dict(expert=O3[s]['expert'], r3=O3[s]['student'], r4=O4[s]['student'])))
    for mname, _ in MAPS_UI[1:]:
        for r in E['per_seed'][mname]:
            rows.append(dict(map=mname, seed=r['seed'], m={d: r[d] for d in DRV}))
    with Pool(8) as p:
        sc = p.map(scen_of, [(r['map'], r['seed']) for r in rows], chunksize=4)
    for r, s_ in zip(rows, sc):
        r['scen'] = SCEN_KO[s_]; r['out'] = {d: outcome(r['m'][d], r['map'] == 'orig') for d in DRV}
    # choose seeds to record: every r4 failure, expert failures, 2 successes per scenario type, then r3 failures (cap per map)
    pick = {}
    for mname, _ in MAPS_UI:
        R = [r for r in rows if r['map'] == mname]; cap = CAP.get(mname, 14); ch = []
        def add(xs):
            for x in xs:
                if x['seed'] not in ch and len(ch) < cap:
                    ch.append(x['seed'])
        add([r for r in R if r['out']['r4'] != 'ok'])
        add([r for r in R if r['out']['expert'] != 'ok'][:2])
        for sk in sorted(set(r['scen'] for r in R)):
            add([r for r in R if r['scen'] == sk and all(o == 'ok' for o in r['out'].values())][:2])
        add([r for r in R if r['out']['r3'] != 'ok'])
        pick[mname] = ch
    jobs = [(mn, s, d) for mn, ss in pick.items() for s in ss for d in DRV]
    os.makedirs('data/ui', exist_ok=True)
    for f in os.listdir('data/ui'):
        if f.startswith('ep_'):
            os.remove(f'data/ui/{f}')
    with Pool(8) as p:
        recs = p.map(record, jobs, chunksize=1)
    by = {}
    for mn, s, d, ep in recs:
        by.setdefault((mn, s), {})[d] = ep
    mism = 0
    for r in rows:
        k = (r['map'], r['seed'])
        if k in by:
            for d in DRV:   # recorded run must reproduce the eval outcome (same seed, same code)
                mism += outcome(by[k][d]['metrics'], r['map'] == 'orig') != r['out'][d]
            fn = f"data/ui/ep_{r['map']}_{r['seed']}.json"
            json.dump(dict(map=r['map'], seed=r['seed'], scen=r['scen'], drivers=by[k]), open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
            r['file'] = fn; r['turns'] = by[k]['expert']['turns']
        else:
            r['file'] = None
        r.pop('m')
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['expert', 'r3', 'r4'], driver_ko={'expert': '선생님', 'r3': 'r3', 'r4': 'r4'},
               maps=[dict(key=k, label=l, static=gstatic(k)) for k, l in MAPS_UI], scen=['끼어들기', '신호위반차', '급정거차', '무단횡단', '일반'],
               note='성공 = 완주 + 신호위반 없음. 원래 교차로/새 도로는 성격 없는 일반 교통(무단횡단 = 기존 무단횡단 보행자). 성격 많은 = 위험 상황 90%.',
               rows=rows, outcome_mismatch=int(mism))
    json.dump(cat, open('data/ui/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('rows', len(rows), 'recorded', len(by), 'mismatch', mism, {k: len(v) for k, v in pick.items()}, f'{time.time() - t0:.0f}s')
