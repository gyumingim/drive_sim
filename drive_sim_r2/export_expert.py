"""Expert sanity check on eval seeds + export a dozen varied expert episodes for the viewer.
Usage: python export_expert.py --n 100 --seed0 100000 --k 12"""
import argparse, json, time, os
import numpy as np
import sim

TURN_KO = ['좌회전', '직진', '우회전']


def run(seed, record):
    w = sim.World(seed)
    frames = []
    while True:
        wps = sim.expert_plan(w)
        if record:
            e = w.ego
            frames.append(dict(
                e=[round(e['x'], 2), round(e['y'], 2), round(e['yaw'], 3), round(e['v'], 2)],
                c=[[c['id'], round(float(c['p'][0]), 2), round(float(c['p'][1]), 2), round(c['yaw'], 3)] for c in w.cars],
                p=[[round(float(p['p'][0]), 2), round(float(p['p'][1]), 2), round(float(np.arctan2(p['vel'][1], p['vel'][0])), 2)] for p in w.peds],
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
    if not m['completed']:
        tags.append('미완료')
    return w, m, tags, frames


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed0', type=int, default=100000)
    ap.add_argument('--k', type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for s in range(a.seed0, a.seed0 + a.n):
        w, m, tags, _ = run(s, False)
        rows.append(dict(seed=s, tags=tags, m=m))
    keys = ['completed', 'progress', 'collision_car', 'collision_ped', 'red', 'off_route', 'timeout', 'avg_speed']
    agg = {k: round(float(np.mean([r['m'][k] for r in rows])), 4) for k in keys}
    print('EXPERT SANITY on', a.n, 'eval seeds:', json.dumps(agg))
    # choose varied episodes: cover tag combos, prefer interesting ones
    want = [('좌회전', '빨간불'), ('좌회전', '보행자'), ('좌회전',), ('직진', '빨간불'), ('직진', '보행자'), ('직진',),
            ('우회전', '보행자'), ('우회전', '빨간불'), ('우회전',), ('보행자', '빨간불'), ('미완료',), ('직진', '보행자', '빨간불')]
    chosen = []
    for wt in want:
        for r in rows:
            if r['seed'] not in chosen and all(t in r['tags'] for t in wt):
                chosen.append(r['seed']); break
    for r in rows:
        if len(chosen) >= a.k:
            break
        if r['seed'] not in chosen:
            chosen.append(r['seed'])
    chosen = chosen[:a.k]
    os.makedirs('data/episodes', exist_ok=True)
    index = []
    for s in chosen:
        w, m, tags, frames = run(s, True)
        ep = dict(seed=s, route=w.route.id, turn=w.route.turn, tags=tags, metrics=m, events=w.events,
                  goal=w.route.pos(w.route.s_goal).round(2).tolist(), frames=frames)
        json.dump(dict(expert=ep), open(f'data/episodes/ep_{s}.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        index.append(dict(seed=s, tags=tags, file=f'data/episodes/ep_{s}.json', drivers=['expert'],
                          metrics={'expert': {k: m[k] for k in keys + ['steps']}}))
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), eval_seeds=[a.seed0, a.seed0 + a.n - 1],
               expert=agg, student=None, note='student not trained yet', map=sim.static_map(), episodes=index,
               seconds=round(time.time() - t0, 1))
    json.dump(out, open('data/index.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    json.dump(dict(created=out['created'], eval_seeds=out['eval_seeds'], expert=agg,
                   per_seed=[dict(seed=r['seed'], tags=r['tags'], **r['m']) for r in rows]),
              open('data/expert_metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('exported', chosen, 'in', out['seconds'], 's')
