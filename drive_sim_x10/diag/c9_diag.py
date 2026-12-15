"""cyc9 diagnosis of barrier/curb contacts during the turn-around. Seeds: diag-only ranges (never data / gate / final):
  held=False (training geometry) 70,000,000.. ; held=True (test geometry params, diag seeds) 71,000,000..
python diag/c9_diag.py ex   HELD SEED0 N            -> diag/ex_h{HELD}.json  expert margins (min slack to barrier/curb in man mode)
python diag/c9_diag.py cl   NAME=CKPT HELD SEED0 N  -> diag/cl9_NAME_h{HELD}.json  student closed loop: contact phase/speed/steer/
                                                       deviation from plan, perception of the contacted object, expert takeover
python diag/c9_diag.py lab  FILE.npz                -> diag/lab_<file>.json  DAgger label quality at man-mode samples
slack = min distance of the 3 car circles to the barrier/curb rectangles minus (HW - 0.02)  (= collision test in SWorld.step; < 0 = contact).
Run from drive_sim_x9/."""
import sys, os, json, math, time, copy
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.getcwd())
import sim, scen
from scen import HW, rect_dist
from sim import car_circles, to_world

OUT = 'diag'


def slack(w, x, y, yaw, kinds=('barrier', 'curb')):
    ec = car_circles(x, y, yaw); best = (9.0, None)
    for i, o in enumerate(w.statics):
        if not o['block'] or o['kind'] not in kinds or math.hypot(o['p'][0] - x, o['p'][1] - y) > 8 + max(o['L'], o['W']) / 2:
            continue
        d = float(np.min(rect_dist(ec, o['p'][0], o['p'][1], o['yaw'], o['L'] / 2, o['W'] / 2))) - (HW - 0.02)
        if d < best[0]:
            best = (d, i)
    return best


def label_slack(w, wps):
    """Min slack along a plan (ego-frame waypoints): poses at the waypoints, heading from the motion direction (reverse-aware)."""
    e = w.ego
    P = np.vstack([[e['x'], e['y']], to_world(np.asarray(wps, float), e['x'], e['y'], e['yaw'])])
    yaw = e['yaw']; m = 9.0
    for a, b in zip(P[:-1], P[1:]):
        d = b - a
        if np.linalg.norm(d) > 0.05:
            h = math.atan2(d[1], d[0]); fw = math.cos(h - yaw) >= 0
            yaw = h if fw else sim.wrap(h + math.pi)
        m = min(m, slack(w, b[0], b[1], yaw)[0])
    return m


def plen(wps):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], wps]), axis=0), axis=1).sum())


def phase(w):
    e = w.ego
    if w.mode == 'drive':
        if w.turn_pending:
            return 'approach'
        return 'post' if w.rerouted == 'turn' else None
    xm = w._xm
    if xm is None:
        return 'man_init'
    pts, dirn = xm['segs'][xm['i']]
    last = xm['i'] >= len(xm['segs']) - 1
    rem = (len(pts) - 1 - xm['k']) * 0.1
    if last:
        return 'join'
    if rem < 0.6 and abs(e['v']) < 0.15:
        return 'cusp'
    return 'reverse' if dirn < 0 else 'fwd_arc'


def deviation(w):
    if w.mode != 'man' or w._xm is None:
        return None
    pts, _ = w._xm['segs'][w._xm['i']]
    return float(np.min(np.linalg.norm(pts - np.array([w.ego['x'], w.ego['y']]), axis=1)))


def in_tokens(w, i, max_obj=40):
    e = w.ego
    idx = sorted(w.perc_obj, key=lambda j: math.hypot(w.statics[j]['p'][0] - e['x'], w.statics[j]['p'][1] - e['y']))[:max_obj]
    return dict(perceived=i in w.perc_obj, in_tokens=i in idx, n_perc=len(w.perc_obj), rank=idx.index(i) if i in idx else -1)


def takeover(w):
    """Expert drives from a copy of the current state; returns (outcome, min slack)."""
    import scen_eval
    w2 = copy.deepcopy(w); ms = 9.0
    while True:
        done = w2.step(scen.expert_plan_s(w2))
        if w2.mode == 'man' or w2.turn_pending:
            ms = min(ms, slack(w2, w2.ego['x'], w2.ego['y'], w2.ego['yaw'])[0])
        if done:
            break
    return scen_eval.outcome(w2.metrics()), round(ms, 3)


def ex_job(args):
    seed, held = args
    import scen_eval
    sim.DEADZONE = 0.5
    mp = scen.build_clo(seed, held=held); w = scen.SWorld(mp, seed)
    ms = 9.0; ms_by = {}; mk = None
    while True:
        ph = phase(w)
        done = w.step(scen.expert_plan_s(w))
        if w.mode == 'man':
            s, i = slack(w, w.ego['x'], w.ego['y'], w.ego['yaw'])
            p2 = phase(w)
            if s < ms:
                ms, mk = s, w.statics[i]['kind'] if i is not None else None
            ms_by[p2] = min(ms_by.get(p2, 9.0), s)
        if done:
            break
    m = w.metrics()
    return dict(seed=seed, turn=w.rerouted == 'turn', out=scen_eval.outcome(m), min_slack=round(ms, 3), min_kind=mk,
                by_phase={k: round(v, 3) for k, v in ms_by.items()}, nseg=len(w._xm['segs']) if w._xm else 0, params=mp.params)


_nets = {}


def cl_job(args):
    seed, held, name, ckpt, do_take = args
    import torch, student_s, scen_eval
    from model import load_student
    sim.DEADZONE = 0.5
    if name not in _nets:
        torch.set_num_threads(1); _nets[name] = load_student(ckpt)
    net = _nets[name]
    mp = scen.build_clo(seed, held=held); w = scen.SWorld(mp, seed)
    hist = []; snaps = []; lab = []; turned = False
    while True:
        ws = student_s.plan_s(net, w)
        ph = phase(w)
        if ph in ('approach', 'man_init', 'reverse', 'fwd_arc', 'cusp', 'join'):
            we = scen.expert_plan_s(w)
            s_now, _ = slack(w, w.ego['x'], w.ego['y'], w.ego['yaw'])
            dev = deviation(w)
            ge = -1 if (len(we) and np.any(np.linalg.norm(we, axis=1) > 0.2) and we[np.where(np.linalg.norm(we, axis=1) > 0.2)[0][0], 0] < -0.05) else 1
            gs = -1 if (len(ws) and np.any(np.linalg.norm(ws, axis=1) > 0.2) and ws[np.where(np.linalg.norm(ws, axis=1) > 0.2)[0][0], 0] < -0.05) else 1
            row = dict(t=w.step_i, ph=ph, v=round(w.ego['v'], 3), steer=round(w.ego.get('steer', 0.0), 3), slack=round(s_now, 3),
                       dev=None if dev is None else round(dev, 3), ge=ge, gs=gs, pe=round(plen(we), 2), ps=round(plen(ws), 2),
                       err=round(float(np.linalg.norm(ws - we, axis=1).mean()), 3))
            if w.mode == 'man':
                row['lab_slack'] = round(label_slack(w, we), 3); row['stu_slack'] = round(label_slack(w, ws), 3)
            hist.append(row)
            if do_take and w.mode == 'man' and w.step_i % 25 == 0:
                snaps.append((w.step_i, ph, round(s_now, 3), copy.deepcopy(w)))
        n0 = len(w.events)
        done = w.step(ws)
        if done:
            break
    m = w.metrics(); out = scen_eval.outcome(m)
    ev = [x for x in w.events if x['type'] not in ('note',)]
    res = dict(seed=seed, turn=w.rerouted == 'turn', out=out, ev=ev[:3], man_entered=w._xm is not None,
               turn_done=any(x.get('label') == '방향 전환 완료' for x in w.events), steps=m['steps'])
    if m.get('collision_obj'):
        # contacted object = the one with the smallest slack now
        s, i = slack(w, w.ego['x'], w.ego['y'], w.ego['yaw'], kinds=('barrier', 'curb', 'wall'))
        o = w.statics[i]
        res['contact'] = dict(kind=o['kind'], slack=round(s, 3), pre=hist[-12:], tok=in_tokens(w, i, getattr(net, 'max_obj', 40) or 40),
                              mode=w.mode, nseg=len(w._xm['segs']) if w._xm else 0, seg_i=w._xm['i'] if w._xm else -1)
        # expert takeover from 10 steps before contact (re-simulate the student to that point)
        if do_take:
            t_c = w.step_i
            w3 = scen.SWorld(scen.build_clo(seed, held=held), seed)
            while w3.step_i < max(0, t_c - 10):
                if w3.step(student_s.plan_s(net, w3)):
                    break
            if not w3.done:
                res['contact']['take10'] = takeover(w3)
            w3 = scen.SWorld(scen.build_clo(seed, held=held), seed)
            while w3.step_i < max(0, t_c - 30):
                if w3.step(student_s.plan_s(net, w3)):
                    break
            if not w3.done:
                res['contact']['take30'] = takeover(w3)
    res['take'] = [dict(t=t, ph=ph, slack=s, res=takeover(ww)) for t, ph, s, ww in snaps[:6]]
    # per-phase summaries
    agg = {}
    for r in hist:
        a = agg.setdefault(r['ph'], dict(n=0, gear_mis=0, err=0.0, dev_max=0.0, min_slack=9.0, lab_pen=0, lab_n=0, stu_pen=0))
        a['n'] += 1; a['gear_mis'] += int(r['ge'] != r['gs'] and r['pe'] > 0.3); a['err'] += r['err']
        a['dev_max'] = max(a['dev_max'], r['dev'] or 0.0); a['min_slack'] = min(a['min_slack'], r['slack'])
        if 'lab_slack' in r:
            a['lab_n'] += 1; a['lab_pen'] += int(r['lab_slack'] < 0); a['stu_pen'] += int(r['stu_slack'] < 0)
    for a in agg.values():
        a['err'] = round(a['err'] / max(1, a['n']), 3); a['dev_max'] = round(a['dev_max'], 3); a['min_slack'] = round(a['min_slack'], 3)
    res['agg'] = agg
    return res


def lab_file(path, maxep=400):
    """DAgger label quality on man-mode samples: rebuild the map from the episode seed (held=False, gen_s), reconstruct the world
    state only geometrically (ego pose) -> slack now, slack along the label."""
    import gen_s
    z = np.load(path)
    man = z['man'].astype(bool); src = z['src']
    idx = np.where(man)[0]
    ego = z['ego'][idx]; wps = z['wps'][idx]; epi = z['episode'][idx]; nav = z['nav'][idx]
    rows = []; cache = {}
    for j, (e, wp, s, nv) in enumerate(zip(ego, wps, epi, nav)):
        if s not in cache:
            if len(cache) >= maxep:
                continue
            mp = scen.build_clo(int(s), held=False); W = scen.SWorld(mp, int(s)); cache[s] = W
        W = cache[s]; W.ego['x'], W.ego['y'], W.ego['yaw'], W.ego['v'] = float(e[0]), float(e[1]), float(e[2]), float(e[3])
        sn, _ = slack(W, W.ego['x'], W.ego['y'], W.ego['yaw'])
        ls = label_slack(W, wp)
        gear = int(nv[0] - nv[1])
        rows.append((int(s), sn, ls, plen(wp), gear, float(e[3])))
    A = np.array([r[1:] for r in rows]) if rows else np.zeros((0, 5))
    def frac(mask):
        return round(float(mask.mean()), 4) if len(mask) else None
    near = A[:, 0] < 0.3
    out = dict(file=path, created=time.strftime('%Y-%m-%d %H:%M:%S'), man_samples=int(len(idx)), analysed=len(rows), episodes=len(cache),
               slack_now_lt0=int((A[:, 0] < 0).sum()), slack_now_lt03=int(near.sum()),
               label_pen_all=frac(A[:, 1] < 0), label_pen_given_near=frac(A[near, 1] < 0),
               label_reduces_given_near=frac(A[near, 1] < A[near, 0] - 0.02),
               label_empty_given_near=frac(A[near, 2] < 0.3), label_empty_all=frac(A[:, 2] < 0.3),
               slack_now_pct=[round(float(q), 3) for q in np.percentile(A[:, 0], [1, 5, 10, 25, 50])] if len(A) else None,
               ep_with_contact_state=len({r[0] for r in rows if r[1] < 0}))
    return out


if __name__ == '__main__':
    mode = sys.argv[1]
    t0 = time.time()
    if mode == 'ex':
        held, s0, n = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        with Pool(15) as p:
            R = p.map(ex_job, [(s, bool(held)) for s in range(s0, s0 + n)])
        T = [r for r in R if r['turn']]
        ms = np.array([r['min_slack'] for r in T])
        summ = dict(n=len(R), turn=len(T), ok=sum(r['out'] == 'ok' for r in T), outs={o: sum(r['out'] == o for r in T) for o in set(r['out'] for r in T)},
                    min_slack_pct=[round(float(q), 3) for q in np.percentile(ms, [0, 5, 10, 25, 50, 75])] if len(ms) else None,
                    lt5cm=int((ms < 0.05).sum()), lt10cm=int((ms < 0.10).sum()), lt20cm=int((ms < 0.2).sum()), lt30cm=int((ms < 0.3).sum()),
                    by_phase_med={ph: round(float(np.median([r['by_phase'][ph] for r in T if ph in r['by_phase']])), 3)
                                  for ph in ('reverse', 'fwd_arc', 'cusp', 'join')},
                    by_phase_min={ph: round(float(np.min([r['by_phase'][ph] for r in T if ph in r['by_phase']])), 3)
                                  for ph in ('reverse', 'fwd_arc', 'cusp', 'join')},
                    min_kind={k: sum(r['min_kind'] == k for r in T) for k in set(r['min_kind'] for r in T)})
        out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=sys.argv[1:], code='drive_sim_x9 scen.py', summary=summ, rows=R)
        fn = f'{OUT}/ex_h{held}_{s0}.json'; json.dump(out, open(fn, 'w'), indent=1, default=str); print(fn, json.dumps(summ, indent=1))
    elif mode == 'cl':
        name, ckpt = sys.argv[2].split('='); held, s0, n = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        take = int(sys.argv[6]) if len(sys.argv) > 6 else 1
        with Pool(15) as p:
            R = p.map(cl_job, [(s, bool(held), name, ckpt, take) for s in range(s0, s0 + n)], chunksize=1)
        T = [r for r in R if r['turn']]
        C = [r for r in T if 'contact' in r]
        def cnt(lst, f):
            d = {}
            for r in lst:
                k = f(r); d[k] = d.get(k, 0) + 1
            return d
        summ = dict(n=len(R), turn=len(T), outs=cnt(T, lambda r: r['out']), turn_done=sum(r['turn_done'] for r in T), contacts=len(C),
                    contact_kind=cnt(C, lambda r: r['contact']['kind']),
                    contact_phase=cnt(C, lambda r: r['contact']['pre'][-1]['ph'] if r['contact']['pre'] else r['contact']['mode']),
                    contact_v=[r['contact']['pre'][-1]['v'] for r in C if r['contact']['pre']],
                    contact_steer=[r['contact']['pre'][-1]['steer'] for r in C if r['contact']['pre']],
                    contact_dev=[r['contact']['pre'][-1]['dev'] for r in C if r['contact']['pre']],
                    contact_gear_stu_vs_exp=cnt(C, lambda r: f"{r['contact']['pre'][-1]['gs']}/{r['contact']['pre'][-1]['ge']}" if r['contact']['pre'] else '?'),
                    contact_label_slack=[r['contact']['pre'][-1].get('lab_slack') for r in C if r['contact']['pre']],
                    contact_perceived=sum(r['contact']['tok']['perceived'] for r in C), contact_in_tokens=sum(r['contact']['tok']['in_tokens'] for r in C),
                    take10=cnt(C, lambda r: (r['contact'].get('take10') or ['n/a'])[0]), take30=cnt(C, lambda r: (r['contact'].get('take30') or ['n/a'])[0]),
                    take_periodic=cnt([t for r in T for t in r['take']], lambda t: t['res'][0]),
                    take_periodic_fail_slack=[t['slack'] for r in T for t in r['take'] if t['res'][0] != 'ok'])
        agg = {}
        for r in T:
            for ph, a in r['agg'].items():
                b = agg.setdefault(ph, dict(n=0, gear_mis=0, lab_n=0, lab_pen=0, stu_pen=0, err_sum=0.0))
                b['n'] += a['n']; b['gear_mis'] += a['gear_mis']; b['lab_n'] += a['lab_n']; b['lab_pen'] += a['lab_pen']; b['stu_pen'] += a['stu_pen']
                b['err_sum'] += a['err'] * a['n']
        for b in agg.values():
            b['err'] = round(b.pop('err_sum') / max(1, b['n']), 3)
        summ['phase_agg'] = agg
        out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=sys.argv[1:], code='drive_sim_x9 scen.py', summary=summ, rows=R)
        fn = f'{OUT}/cl9_{name}_h{held}_{s0}.json'; json.dump(out, open(fn, 'w'), indent=1, default=str)
        print(fn); print(json.dumps(summ, default=str)[:4000])
    elif mode == 'lab':
        out = lab_file(sys.argv[2])
        fn = f"{OUT}/lab_{os.path.basename(sys.argv[2]).replace('.npz', '')}.json"; json.dump(out, open(fn, 'w'), indent=1)
        print(fn, json.dumps(out))
    print(f'done {time.time() - t0:.0f}s')
