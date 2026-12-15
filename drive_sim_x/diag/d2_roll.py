"""Closed-loop obstacle diag: expert / s1 / s1 with obj tokens masked / s1 with route mask frozen to nominal."""
import sys, json, math, numpy as np, torch
sys.path.insert(0, '.')
from multiprocessing import Pool
import sim, scen, student_s, model
_net = {}
def job(a):
    fam, seed, held, mode, ckpt = a
    sim.DEADZONE = 0.5; torch.set_num_threads(1)
    if ckpt not in _net: _net[ckpt] = model.load_student(ckpt)
    net = _net[ckpt]
    mp = scen.BUILDERS[fam](seed, held=held); w = scen.SWorld(mp, seed)
    nom = mp.paths[0]; byp = mp.paths[1]
    orig = student_s.obj_tok
    if mode == 'noobj':
        student_s.obj_tok = lambda ego, objs, om: orig(ego, objs, torch.zeros_like(om))
    tr = []
    while True:
        e = w.ego
        ex = scen.expert_plan_s(w)
        if mode == 'expert': wps = ex
        else: wps = student_s.plan_s(net, w)
        s0, lat = nom.project(np.array([e['x'], e['y']]), None) if fam == 'obs' else (e['s'], 0.0)
        sb, latb = (byp.project(np.array([e['x'], e['y']]), None) if fam == 'obs' else (0, 0))
        tr.append((round(float(s0),1), round(float(lat),2), round(float(latb),2), round(e['v'],2), w.route.id, len(w.perc_obj),
                   round(float(wps[3,1]),2), round(float(ex[3,1]),2), round(float(np.linalg.norm(wps[-1])),1), round(float(np.linalg.norm(ex[-1])),1), w.mode))
        if w.step(wps): break
    student_s.obj_tok = orig
    m = w.metrics(); ev = [x for x in w.events if x['type'] != 'note']
    hit = None
    for x in ev:
        if x['type'].startswith('collision'): hit = (x['type'], x.get('other'), x.get('why'))
    return dict(fam=fam, seed=seed, held=held, mode=mode, ok=int(m['completed']), to=int(m['timeout']), off=int(m['off_route']), hit=hit, steps=m['steps'],
                params=mp.params, zone=(mp.paths[1].zones[0] if fam=='obs' else None), tr=tr)
if __name__ == '__main__':
    ck = sys.argv[1]; out = sys.argv[2]; fam = sys.argv[3]; modes = sys.argv[4].split(',')
    seeds = [(s, True) for s in range(900000, 900010)] + [(s, False) for s in range(8000000, 8000012)]
    jobs = [(fam, s, h, m, ck) for m in modes for s, h in seeds]
    with Pool(4) as p: res = p.map(job, jobs, chunksize=1)
    json.dump(res, open(out, 'w'), default=str)
    for m in modes:
        for h in (True, False):
            rr = [r for r in res if r['mode'] == m and r['held'] == h]
            print(m, 'held' if h else 'train', 'n', len(rr), 'ok', sum(r['ok'] for r in rr), 'timeout', sum(r['to'] for r in rr), 'off', sum(r['off'] for r in rr),
                  'hits', [str(r['hit'][1]) if r['hit'] else '-' for r in rr])
