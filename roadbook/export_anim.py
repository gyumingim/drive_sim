"""Export short expert-driven traffic clips (ego + other cars + pedestrians) for each family to roadbook/anim.json.
Uses the r2 code snapshot (drive_sim_d1/r2code) with default env flags (= the r2-era teacher). Illustration only, not an evaluation.
Run: python roadbook/export_anim.py (from drive_sim_project)."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'drive_sim_d1', 'r2code'))
sys.path.insert(1, os.path.join(ROOT, 'drive_sim', 'night'))
import sim, scen, scen_y5, maps, unseen  # noqa: E402

EVERY = 4          # record every 4 sim steps
MAX_STEPS = 520    # cap clip length


def r1(v):
    return round(float(v), 1)


def frame(w):
    e = w.ego
    return dict(e=[r1(e['x']), r1(e['y']), round(float(e['yaw']), 2), r1(e['v'])],
                c=[[r1(c['p'][0]), r1(c['p'][1]), round(float(c['yaw']), 2)] for c in w.cars],
                p=[[r1(p['p'][0]), r1(p['p'][1])] for p in w.peds])


def run(w, plan):
    frames = [frame(w)]
    for i in range(MAX_STEPS):
        if w.done:
            break
        w.step(plan(w))
        if i % EVERY == 0:
            frames.append(frame(w))
    ev = {k: v for k, v in getattr(w, 'ev', {}).items() if isinstance(v, (int, float)) and v}
    return frames, ev


def geo_s(mp):
    return dict(routes=[r.pts[::4].round(1).tolist() for r in mp.paths],
                ego=mp.paths[mp.ego['route']].pts[::4].round(1).tolist(),
                statics=[dict(k=s['kind'], p=np.round(s['p'], 1).tolist(), yaw=round(s['yaw'], 2), L=round(s['L'], 1), W=round(s['W'], 1)) for s in mp.statics])


def geo_g(mp, w):
    return dict(routes=[r.pts[::4].round(1).tolist() for r in mp.routes], ego=w.route.pts[::4].round(1).tolist(), statics=[])


clips = []
picks = [('rot', 123_000_000), ('uns', 123_001_000), ('uny', 124_000_001), ('uny', 124_000_003), ('obs', 123_000_000), ('clo', 123_000_000),
         ('aly', 123_000_000), ('sch', 123_000_000)]
for fam, seed in picks:
    mp = scen_y5.build_uny(seed) if fam == 'uny' else scen.BUILDERS[fam](seed, held=False)
    w = scen.SWorld(mp, seed)
    fr, ev = run(w, scen.expert_plan_s)
    clips.append(dict(fam=fam, seed=seed, label=mp.label, tags=list(mp.tags), dt=sim.DT * EVERY, frames=fr, ev=ev, **geo_s(mp)))
    print(fam, len(fr), ev, flush=True)
for name, mp, seed in [('sig_train', maps.random_map(125_000_000), 125_000_000), ('sig_train', maps.random_map(125_000_001), 125_000_001)] + \
        [('unseen_eval', m, 77) for m in unseen.make().values()]:
    w = maps.GWorld(mp, seed, defensive=True)
    fr, ev = run(w, maps.expert_plan_g)
    clips.append(dict(fam=name, seed=seed, label=mp.label, tags=[mp.note[:60]], dt=sim.DT * EVERY, frames=fr, ev=ev, **geo_g(mp, w)))
    print(name, mp.label, len(fr), ev, flush=True)

out = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), source='drive_sim_d1/r2code, default flags (r2-era teacher), illustration only', clips=clips)
with open(os.path.join(HERE, 'anim.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)
print('wrote anim.json', os.path.getsize(os.path.join(HERE, 'anim.json')) // 1024, 'KB')
