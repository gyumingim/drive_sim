"""Closed-loop eval of expert and student on the SAME seeds with the SAME controller, + viewer export.
Usage: python eval.py --ckpt data/student_r1.pt --tag r1 [--n 100 --seed0 100000 --k 12]"""
import argparse, json, time, os
import numpy as np
from multiprocessing import Pool
import sim

TURN_KO = ['좌회전', '직진', '우회전']
KEYS = ['completed', 'progress', 'collision_car', 'collision_ped', 'red', 'off_route', 'timeout', 'avg_speed']
_net = None


def _load(ckpt):
    global _net
    if _net is None and ckpt:
        import torch
        from model import load_student
        torch.set_num_threads(1)
        _net = load_student(ckpt)
    return _net


def plan(w, driver, ckpt):
    if driver == 'expert':
        return sim.expert_plan(w)
    from model import plan_for
    return plan_for(_load(ckpt), w)


def run(args):
    seed, driver, ckpt, record, dz = args
    sim.DEADZONE = dz            # controller dead zone (spawned workers re-import sim, so pass it explicitly)
    w = sim.World(seed)
    frames = []
    while True:
        wps = plan(w, driver, ckpt)
        if record:
            e = w.ego
            cv = {c['id']: c['vis'] for c in w.perc_cars}; pv = {p['id']: p['vis'] for p in w.perc_peds}   # 1 seen, 2 remembered, 0 not perceived
            frames.append(dict(
                e=[round(e['x'], 2), round(e['y'], 2), round(e['yaw'], 3), round(e['v'], 2)],
                c=[[c['id'], round(float(c['p'][0]), 2), round(float(c['p'][1]), 2), round(c['yaw'], 3), cv.get(c['id'], 0)] for c in w.cars],
                p=[[round(float(p['p'][0]), 2), round(float(p['p'][1]), 2), round(float(np.arctan2(p['vel'][1], p['vel'][0])), 2), pv.get(p['id'], 0)] for p in w.peds],
                l=[list(x) for x in w.lights()],
                w=sim.to_world(wps, e['x'], e['y'], e['yaw']).round(2).tolist()))
        if w.step(wps):
            break
    m = w.metrics()
    tags = [TURN_KO[w.route.turn]]
    if w.saw_red:
        tags.append('빨간불')
    if (w.jay is not None and w.jay['done']) or w.min_ped_dist < 8:
        tags.append('보행자')
    ep = dict(seed=seed, route=w.route.id, turn=w.route.turn, tags=tags, metrics=m, events=w.events,
              goal=w.route.pos(w.route.s_goal).round(2).tolist(), frames=frames) if record else None
    return dict(seed=seed, driver=driver, m=m, tags=tags, ep=ep)


def failed(m, mexp=None):
    """Student failure: collision / red light / off route, or timeout on a seed the expert completed."""
    to = m['timeout'] and (mexp is None or mexp['completed'])
    return bool(m['collision_car'] or m['collision_ped'] or m['red'] or m['off_route'] or to)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='data/student_r1.pt')
    ap.add_argument('--tag', default='r1')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed0', type=int, default=100000)
    ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--export', type=int, default=1)
    ap.add_argument('--deadzone', type=float, default=0.5, help='controller hold-brake dead zone (m); 0 = v2 behaviour')
    a = ap.parse_args()
    t0 = time.time()
    seeds = list(range(a.seed0, a.seed0 + a.n))
    with Pool(a.procs) as p:
        res = p.map(run, [(s, d, a.ckpt, False, a.deadzone) for d in ('expert', 'student') for s in seeds], chunksize=2)
    R = {(r['driver'], r['seed']): r for r in res}
    agg = {d: {k: round(float(np.mean([R[(d, s)]['m'][k] for s in seeds])), 4) for k in KEYS} for d in ('expert', 'student')}
    print('EVAL', json.dumps(agg, ensure_ascii=False), f'{time.time() - t0:.0f}s', flush=True)
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), tag=a.tag, ckpt=a.ckpt, seeds=[seeds[0], seeds[-1]], deadzone=a.deadzone,
               controller='shared pure-pursuit + speed-from-waypoints (sim.World.control)', metrics=agg,
               per_seed=[dict(seed=s, tags=R[('expert', s)]['tags'], expert=R[('expert', s)]['m'], student=R[('student', s)]['m']) for s in seeds])
    json.dump(out, open(f'data/eval_{a.tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if not a.export:
        raise SystemExit
    # pick episodes: the same 12 varied seeds as before (from current index if present) + up to 6 student failures
    old = []
    if os.path.exists('data/index.json'):
        old = [e['seed'] for e in json.load(open('data/index.json', encoding='utf-8'))['episodes'] if e['seed'] in seeds][:a.k]
    fails = [s for s in seeds if failed(R[('student', s)]['m'], R[('expert', s)]['m']) and s not in old][:6]
    chosen = old + fails
    with Pool(a.procs) as p:
        recs = p.map(run, [(s, d, a.ckpt, True, a.deadzone) for s in chosen for d in ('expert', 'student')])
    os.makedirs('data/episodes', exist_ok=True)
    index = []
    for s in chosen:
        e = next(r for r in recs if r['seed'] == s and r['driver'] == 'expert')
        st = next(r for r in recs if r['seed'] == s and r['driver'] == 'student')
        tags = list(e['tags'])
        if failed(st['m'], e['m']):
            tags.append('실패')
        json.dump(dict(expert=e['ep'], student=st['ep']), open(f'data/episodes/ep_{s}.json', 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        index.append(dict(seed=s, tags=tags, file=f'data/episodes/ep_{s}.json', drivers=['expert', 'student'],
                          metrics={d: {k: r['m'][k] for k in KEYS + ['steps']} for d, r in (('expert', e), ('student', st))}))
    loss = None
    lp = a.ckpt.replace('.pt', '_log.json')
    if os.path.exists(lp):
        lg = json.load(open(lp)); loss = [dict(epoch=r['epoch'], train=r['train_l1'], val=r['val_l1']) for r in lg['epochs']]
    rounds = {}
    for f in sorted(os.listdir('data')):
        if f.startswith('eval_r') and f.endswith('.json'):
            ej = json.load(open(f'data/{f}', encoding='utf-8')); rounds[ej['tag']] = ej['metrics']['student']
    idx = dict(created=out['created'], eval_seeds=out['seeds'], expert=agg['expert'], student=agg['student'], student_tag=a.tag,
               student_rounds=rounds, ckpt=a.ckpt, loss=loss, map=sim.static_map(), episodes=index)
    json.dump(idx, open('data/index.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', chosen, f'{time.time() - t0:.0f}s')
