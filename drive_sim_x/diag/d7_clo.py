"""Closed-loop turn-around diag (clo, held seeds 900050..): student drives, expert shadows (labels) each step."""
import sys, json, math, numpy as np, torch, collections
sys.path.insert(0, '.')
from multiprocessing import Pool
import sim, scen, student_s, model
_net = {}
def dirn_of(wps):
    nrm = np.linalg.norm(wps, axis=1); mv = np.where(nrm > 0.2)[0]
    return 0 if not len(mv) else (-1 if wps[mv[0], 0] < -0.05 else 1)
def job(a):
    seed, held, mode = a
    sim.DEADZONE = 0.5; torch.set_num_threads(1)
    if 'n' not in _net: _net['n'] = model.load_student('data/student_s1.pt')
    net = _net['n']
    mp = scen.BUILDERS['clo'](seed, held=held); w = scen.SWorld(mp, seed)
    fr = mp.ego.get('frame'); tr = []; enter = None
    while True:
        e = w.ego; ex = scen.expert_plan_s(w)
        wps = ex if mode == 'expert' else student_s.plan_s(net, w)
        if w.mode == 'man':
            if enter is None:
                b = w.statics[mp.ego['barrier']]; enter = dict(v=e['v'], dist_barrier=math.hypot(b['p'][0]-e['x'], b['p'][1]-e['y']))
                o, th0 = np.asarray(fr['o']), fr['th']; c, s_ = math.cos(th0), math.sin(th0); dd = np.array([e['x'], e['y']]) - o
                enter.update(x=dd[0]*c+dd[1]*s_, y=-dd[0]*s_+dd[1]*c, th=float(scen.wrap(e['yaw']-th0)), yl=fr['yl'], yr=fr['yr'], xw=fr['xw'])
            xm = w._xm; pts, sd = xm['segs'][xm['i']]
            dev = float(np.min(np.linalg.norm(pts - np.array([e['x'], e['y']]), axis=1)))
            tr.append((xm['i'], sd, round(dev, 2), round(e['v'], 2), dirn_of(wps), dirn_of(ex), round(float(np.linalg.norm(wps[1]-ex[1])), 2), len(xm['segs'])))
        if w.step(wps): break
    m = w.metrics(); ev = [x for x in w.events if x['type'].startswith('coll') or x['type'] == 'off_route']
    return dict(seed=seed, ok=int(m['completed']), rer=w.rerouted, mode=w.mode, hit=(ev[-1].get('other') if ev else None), steps=m['steps'], enter=enter, tr=tr, n_obj=len(w.perc_obj))
if __name__ == '__main__':
    held = sys.argv[1] == '1'; mode = sys.argv[2]; seeds = range(900050, 900100) if held else range(8200000, 8200050)
    with Pool(4) as p: res = p.map(job, [(s, held, mode) for s in seeds], chunksize=1)
    json.dump(res, open(f'diag/clo50_{"held" if held else "train"}_{mode}.json', 'w'), default=str)
    C = collections.Counter((r['rer'], 'ok' if r['ok'] else f"fail:{r['hit']} in {r['mode']}") for r in res); print(dict(C))
    for r in [r for r in res if r['rer'] == 'turn']:
        tr = r['tr']
        if not tr: print(r['seed'], 'no man mode', r['hit']); continue
        last = tr[-1]; mism = np.mean([t[4] != t[5] for t in tr]); dev = max(t[2] for t in tr)
        seg_hit = (last[0], 'fwd' if last[1] > 0 else 'rev', 'of', last[7])
        en = r['enter']
        print(r['seed'], 'OK ' if r['ok'] else 'HIT', r['hit'], 'man steps', len(tr), 'seg at end', seg_hit, 'max dev from expert arc %.2f' % dev, 'dev at end %.2f' % last[2], 'v_end', last[3],
              'dir mismatch %.2f' % mism, '| entry: x=%.1f (wall xw=%.1f) y=%.2f th=%.2f yl=%.2f yr=%.2f' % (en['x'], en['xw'], en['y'], en['th'], en['yl'], en['yr']))
