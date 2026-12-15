"""Export sample road layouts of every scenario family (r2 code snapshot) to roadbook/maps.json for the web page.
Run: python roadbook/export_maps.py  (from drive_sim_project). Reads drive_sim_d1/r2code + drive_sim/night/unseen.py; writes only roadbook/."""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'drive_sim_d1', 'r2code'))
sys.path.insert(1, os.path.join(ROOT, 'drive_sim', 'night'))
import scen, scen_y5, maps, unseen  # noqa: E402

N = 3  # samples per family


def poly(p, step=4):
    p = np.asarray(p, float)
    q = p[::step]
    if len(p) and not np.allclose(q[-1], p[-1]):
        q = np.vstack([q, p[-1]])
    return np.round(q, 1).tolist()


def ego_route(mp):
    e = getattr(mp, 'ego', None)
    if isinstance(e, dict):
        for k in ('path', 'route', 'pid'):
            if k in e:
                v = e[k]
                return v if isinstance(v, int) else getattr(v, 'id', None)
    return None


def from_smap(mp):
    paths = mp.paths if isinstance(mp.paths, (list, tuple)) else list(mp.paths.values())
    ep = ego_route(mp)
    return dict(
        routes=[dict(id=int(getattr(r, 'id', i)), pts=poly(r.pts), ego=(getattr(r, 'id', None) == ep)) for i, r in enumerate(paths)],
        statics=[dict(kind=s['kind'], p=np.round(s['p'], 1).tolist(), yaw=round(s['yaw'], 2), L=round(s['L'], 1), W=round(s['W'], 1))
                 for s in mp.statics],
        crosswalks=[dict(c=np.round(c['c'], 1).tolist(), along=np.round(c['along'], 3).tolist(), half=round(c['half'], 1)) for c in mp.crosswalks],
        params={k: (round(v, 2) if isinstance(v, float) else v) for k, v in (mp.params or {}).items() if isinstance(v, (int, float, str, bool))},
        density=[round(float(x), 3) for x in mp.density], ped_rate=[round(float(x), 3) for x in mp.ped_rate],
        label=mp.label, tags=list(mp.tags))


def from_gmap(mp):
    return dict(routes=[dict(id=r.id, pts=poly(r.pts), ego=False) for r in mp.routes], statics=[], crosswalks=[],
                params={}, density=[0.03, 0.09], ped_rate=[0.02, 0.10], label=mp.label, tags=[mp.note[:80]])


out = dict(made=time.strftime('%Y-%m-%d %H:%M:%S'), source='drive_sim_d1/r2code (r2 snapshot) + drive_sim/night/unseen.py', fams={})
for fam in scen.FAMILIES:
    rows = []
    for held in (False, True):
        for i in range(N if not held else 1):
            seed = 123_000_000 + 1000 * i + (7 if held else 0)
            try:
                rows.append(dict(seed=seed, held=held, **from_smap(scen.BUILDERS[fam](seed, held=held))))
            except Exception as ex:  # report, keep going
                rows.append(dict(seed=seed, held=held, error=repr(ex)))
    out['fams'][fam] = rows
out['fams']['uny'] = [dict(seed=s, held=False, **from_smap(scen_y5.build_uny(s))) for s in (124_000_001, 124_000_002, 124_000_003, 124_000_004)]
out['fams']['sig_train'] = [dict(seed=s, held=False, **from_gmap(maps.random_map(s))) for s in range(125_000_000, 125_000_008)]
out['fams']['sig_eval'] = [dict(seed=0, held=True, name=k, **from_gmap(v)) for k, v in maps.MAPS.items() if k != 'ctrl']
out['fams']['unseen_eval'] = [dict(seed=0, held=True, name=k, **from_gmap(v)) for k, v in unseen.make().items()]
for k, v in out['fams'].items():
    print(k, len(v), [r.get('error', len(r.get('routes', []))) for r in v])
with open(os.path.join(HERE, 'maps.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)
print('wrote', os.path.join(HERE, 'maps.json'), os.path.getsize(os.path.join(HERE, 'maps.json')) // 1024, 'KB')
