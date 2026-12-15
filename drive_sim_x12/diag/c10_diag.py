"""cyc10 diagnosis: cusp approach (end of each non-final turn-around segment). Diag seeds only:
  held=False 70,000,000.. ; held=True 71,000,000..   (never gate 9000xx/905xxx or final 9001xx-9002xx/910xxx/920xxx)
python diag/c10_diag.py run NAME CKPT HELD SEED0 N [TAKE]  -> diag/c10_NAME_h{HELD}.json   (CKPT '' = expert drives)
python diag/c10_diag.py data FILE.npz[,FILE2..]              -> prints near-cusp sample counts / label speed by distance
along = signed along-track distance from the ego to the end (cusp) of the current segment, in the driving direction at the end
(+ = cusp still ahead, - = driven past it). rem = scen.man_nav remaining length (index based, 0.1 m steps, never < 0).
Run from drive_sim_x10/."""
import sys, os, json, math, copy, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'diag'))
import sim, scen
from c9_diag import slack, plen, takeover

BINS = np.round(np.arange(-1.0, 2.01, 0.1), 2)


def along(w):
    xm = w._xm; pts, dirn = xm['segs'][xm['i']]
    end = pts[-1]; prev = pts[max(0, len(pts) - 3)]; d = end - prev; n = np.linalg.norm(d)
    if n < 1e-6:
        return None
    return float(np.dot(end - np.array([w.ego['x'], w.ego['y']]), d / n))


def v05(wps):
    """plan speed over the first 0.5 s (first waypoint distance / 0.5)"""
    return float(np.linalg.norm(wps[0])) / 0.5 if len(wps) else 0.0


_nets = {}


def job(args):
    seed, held, name, ckpt, take = args
    import scen_eval
    sim.DEADZONE = 0.5
    net = None
    if ckpt:
        import torch, student_s
        from model import load_student
        if name not in _nets:
            torch.set_num_threads(1); _nets[name] = load_student(ckpt)
        net = _nets[name]
    w = scen.SWorld(scen.build_clo(seed, held=held), seed)
    rows = []; segs_out = []; cur = None; took = []
    while True:
        we = scen.expert_plan_s(w)
        ws = None
        if net is not None:
            import student_s
            ws = student_s.plan_s(net, w)
        act = we if ws is None else ws
        if w.mode == 'man' and w._xm is not None and w._xm['i'] < len(w._xm['segs']) - 1:
            xm = w._xm; i = xm['i']; pts, dirn = xm['segs'][i]
            a = along(w); nv = scen.man_nav(w)
            key = (i, len(xm['segs']), id(xm['segs'][i][0]))
            if cur is None or cur['key'] != key:
                if cur is not None:
                    segs_out.append({k: v for k, v in cur.items() if k != 'key'})
                cur = dict(key=key, i=i, dirn=int(dirn), L=round((len(pts) - 1) * 0.1, 2), min_along=9.0, v_at_06=None, v_at_03=None, t0=w.step_i)
            if a is not None:
                cur['min_along'] = min(cur['min_along'], a)
                if cur['v_at_06'] is None and a < 0.6:
                    cur['v_at_06'] = round(w.ego['v'], 3)
                if cur['v_at_03'] is None and a < 0.3:
                    cur['v_at_03'] = round(w.ego['v'], 3)
                if take and net is not None and cur['L'] > 1.2 and dirn < 0 and not cur.get('took') and a < 0.6:
                    cur['took'] = True
                    o, ms = takeover(w); took.append(dict(t=w.step_i, along=round(a, 3), v=round(w.ego['v'], 3), out=o, min_slack=ms))
            rows.append(dict(i=i, dirn=int(dirn), L=round((len(pts) - 1) * 0.1, 2), along=None if a is None else round(a, 3), rem=round(float(nv[6]) * 5, 3),
                             v=round(w.ego['v'], 3), pe=round(plen(we), 3), ve=round(v05(we), 3),
                             ps=None if ws is None else round(plen(ws), 3), vs=None if ws is None else round(v05(ws), 3),
                             slack=round(slack(w, w.ego['x'], w.ego['y'], w.ego['yaw'])[0], 3)))
        if w.step(act):
            break
    if cur is not None:
        segs_out.append({k: v for k, v in cur.items() if k != 'key'})
    m = w.metrics()
    return dict(seed=seed, turn=w.rerouted == 'turn', out=scen_eval.outcome(m), contact=bool(m.get('collision_obj')), rows=rows, segs=segs_out, take=took)


def summarize(res):
    tr = [r for r in res if r['turn']]
    allrows = [x for r in tr for x in r['rows'] if x['along'] is not None]
    def last_rev_i(r):
        ii = [s['i'] for s in r['segs'] if s['dirn'] < 0]
        return max(ii) if ii else -1
    longrev = [x for r in tr for x in r['rows'] if x['along'] is not None and x['dirn'] < 0 and x['i'] == last_rev_i(r)]
    def tab(rows):
        out = []
        for lo in BINS[:-1]:
            b = [x for x in rows if lo <= x['along'] < lo + 0.1]
            if not b:
                continue
            f = lambda k: round(float(np.mean([abs(x[k]) for x in b if x[k] is not None])), 3) if any(x[k] is not None for x in b) else None
            out.append(dict(along=round(lo, 2), n=len(b), v=f('v'), rem=f('rem'), pe=f('pe'), ve=f('ve'), ps=f('ps'), vs=f('vs'), slack=round(min(x['slack'] for x in b), 3)))
        return out
    segs = [s for r in tr for s in r['segs']]
    lr = [s for r in tr for s in r['segs'] if s['dirn'] < 0 and s['i'] == last_rev_i(r)]
    ov = [-s['min_along'] for s in lr]
    over = lambda xs, t: sum(x > t for x in xs)
    return dict(n=len(res), n_turn=len(tr), ok=sum(r['out'] == 'ok' for r in tr), contact=sum(r['contact'] for r in tr),
                outs={o: sum(r['out'] == o for r in tr) for o in set(r['out'] for r in tr)},
                last_rev_segs=len(lr), overshoot_mean=round(float(np.mean(ov)), 3) if ov else None, overshoot_max=round(max(ov), 3) if ov else None,
                overshoot_gt_0_1=over(ov, 0.1), overshoot_gt_0_3=over(ov, 0.3),
                v_at_06_med=round(float(np.median([abs(s['v_at_06']) for s in lr if s['v_at_06'] is not None])), 3) if lr else None,
                v_at_03_med=round(float(np.median([abs(s['v_at_03']) for s in lr if s['v_at_03'] is not None])), 3) if lr else None,
                all_segs_overshoot_max=round(max(-s['min_along'] for s in segs), 3) if segs else None,
                take=dict(n=sum(len(r['take']) for r in tr), ok=sum(t['out'] == 'ok' for r in tr for t in r['take']),
                          contact=sum(t['min_slack'] < 0 for r in tr for t in r['take']),
                          outs={o: sum(t['out'] == o for r in tr for t in r['take']) for o in set(t['out'] for r in tr for t in r['take'])}),
                by_along_longrev=tab(longrev))


def data_counts(files):
    out = {}
    for f in files.split(','):
        z = np.load(f)
        if 'nav' not in z.files:
            out[f] = 'no nav'; continue
        man = z['man'] > 0; nav = z['nav'][man]; wps = z['wps'][man]; v = z['ego'][man][:, 3]
        ex, ey = nav[:, 2] * 5, nav[:, 3] * 5; dth = np.arctan2(nav[:, 5], nav[:, 4]); al = ex * np.cos(dth) + ey * np.sin(dth)
        rem = nav[:, 6] * 5; rev = nav[:, 1] > 0.5
        pl = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(wps), 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
        r = dict(man=int(man.sum()), rev=int(rev.sum()), rev_along_lt_1=int((rev & (al < 1.0)).sum()), rev_along_lt_1_5=int((rev & (al < 1.5)).sum()),
                 any_along_lt_1=int((al < 1.0).sum()), rev_past_cusp=int((rev & (al < -0.05)).sum()), bins=[])
        for lo in np.arange(-0.6, 1.6, 0.1):
            b = rev & (al >= lo) & (al < lo + 0.1)
            if b.sum():
                r['bins'].append(dict(along=round(float(lo), 2), n=int(b.sum()), v=round(float(np.abs(v[b]).mean()), 3), rem=round(float(rem[b].mean()), 3),
                                      lab_len=round(float(pl[b].mean()), 3), lab_v05=round(float((np.linalg.norm(wps[b][:, 0], axis=-1) / 0.5).mean()), 3)))
        out[f] = r
        print(f, json.dumps({k: v for k, v in r.items() if k != 'bins'}), flush=True)
        for b in r['bins']:
            print('   ', json.dumps(b))
    return out


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'data':
        r = data_counts(sys.argv[2]); json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), files=sys.argv[2], res=r), open('diag/c10_data_counts.json', 'w'), indent=1)
        sys.exit(0)
    name, ckpt, held, s0, n = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    take = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    procs = int(os.environ.get('PROCS', 15))
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(job, [(s, bool(held), name, ckpt, take) for s in range(s0, s0 + n)], chunksize=1)
    sm = summarize(res)
    print(json.dumps({k: v for k, v in sm.items() if k != 'by_along_longrev'}))
    for b in sm['by_along_longrev']:
        print('  ', json.dumps(b))
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), name=name, ckpt=ckpt, held=held, seed0=s0, n=n, ctrl_fix9=scen.CTRL_FIX9,
                   env={k: v for k, v in os.environ.items() if k.startswith('EXPERT_') or k == 'CTRL_FIX9'},
                   seconds=round(time.time() - t0), summary=sm, per_seed=[{k: v for k, v in r.items() if k != 'rows'} for r in res]),
              open(f'diag/c10_{name}_h{held}.json', 'w'), indent=1)
