"""Expert smoke test on the special-situation scenarios (+ viewer export), and student evaluation.
python scen_eval.py --fams rot,uns --n 5 [--held 1] [--export 1] [--procs 2]          expert smoke test
python scen_eval.py --student data/student_s1.pt --name s1 --suite all --procs 8      student eval -> data/eval_s/<name>.json
  suite scen : held-out params of every family, fixed seeds 900000..900049 (--n_scen 50)
  suite night: the fixed overnight suite via drive_sim/night/night_eval.py (same sets and seeds: orig 100000-100099,
               tee/skew/narrow/double/curve 200000-200049, pers 300000-300299); --night_dir points at that folder
  --student '' with --name expert evaluates the rule-based expert on the same seeds.
Training seeds: 0.. ; held-out seeds: 900000.. (held-out params are fixed per family, see SCENARIOS.md)."""
import argparse, json, os, sys, time, math
import numpy as np
from multiprocessing import Pool
import sim, scen

KEYS = ['completed', 'collision_car', 'collision_ped', 'collision_obj', 'off_route', 'timeout', 'stop_viol', 'speeding', 'reverse_m', 'avg_speed', 'steps']


def outcome(m):
    if m['collision_car'] or m['collision_ped']:
        return 'fault' if m['coll_fault'] else 'unavoid'
    if m['off_route']:
        return 'off'
    if m['stop_viol']:
        return 'red'
    if m['timeout'] or not m['completed']:
        return 'timeout'
    return 'ok'


def static_json(mp):
    st = []
    for o in mp.statics:
        st.append(dict(kind=o['kind'], p=np.round(o['p'], 2).tolist(), yaw=round(o['yaw'], 3), L=o['L'], W=o['W'], h=o.get('h', 1.0),
                       val=o.get('val', 0.0), hazard=bool(o.get('hazard', False)), sign=o.get('sign')))
    d = dict(mp.draw)
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray):
            d[k] = v.round(2).tolist()
    lanes = [dict(pts=np.round(scen.resample(P, 2.0), 2).tolist(), t=int(t)) for P, t in mp.lanes]
    return dict(scen=True, fam=mp.fam, name=mp.name, label=mp.label, draw=d, statics=st, lanes=lanes,
                crosswalks=[dict(c=np.round(c['c'], 2).tolist(), along=np.round(c['along'], 3).tolist(), half=c['half']) for c in mp.crosswalks])


_net = None


def run(args):
    fam, seed, held, record = args[:4]
    ckpt = args[4] if len(args) > 4 else None
    global _net
    sim.DEADZONE = 0.5
    t0 = time.time()
    if ckpt and _net is None:
        import torch
        from model import load_student
        torch.set_num_threads(1); _net = load_student(ckpt)
    mp = scen.BUILDERS[fam](seed, held=held)
    w = scen.SWorld(mp, seed)
    frames = []; marks = []; n_ev = 0; det = None; rev_ov = {}
    if ckpt:
        import student_s
    while True:
        wps = student_s.plan_s(_net, w) if ckpt else scen.expert_plan_s(w)
        if record:
            e = w.ego
            cv = {c['id']: c['vis'] for c in w.perc_cars}; pv = {p['id']: p['vis'] for p in w.perc_peds}
            frames.append(dict(e=[round(e['x'], 2), round(e['y'], 2), round(e['yaw'], 3), round(e['v'], 2)],
                               c=[[c['id'], round(float(c['p'][0]), 2), round(float(c['p'][1]), 2), round(c['yaw'], 3), cv.get(c['id'], 0),
                                   1 if c['pers'] == 'rude' else 0] for c in w.cars],
                               p=[[round(float(p['p'][0]), 2), round(float(p['p'][1]), 2), round(float(np.arctan2(p['vel'][1], p['vel'][0])), 2),
                                   pv.get(p['id'], 0), 2 if p.get('dash') else 0] for p in w.peds],
                               l=[], w=sim.to_world(wps, e['x'], e['y'], e['yaw']).round(2).tolist(),
                               o=sorted(int(i) for i in w.perc_obj), g=-1 if e['v'] < -0.05 else 1, m=w.mode))
        n_ev = len(w.events)
        done = w.step(wps)
        if fam == 'clo' and w.mode == 'man' and w._xm is not None and w._xm['i'] < len(w._xm['segs']) - 1:
            # cyc10: cusp overshoot = how far the ego got past the end of a reverse segment (signed along-track distance, read only)
            pts_, dn_ = w._xm['segs'][w._xm['i']]
            if dn_ < 0 and len(pts_) >= 3:
                dd = pts_[-1] - pts_[-3]; nn = float(np.linalg.norm(dd))
                if nn > 1e-6:
                    al = float(np.dot(pts_[-1] - np.array([w.ego['x'], w.ego['y']]), dd / nn))
                    key = id(pts_); ov = rev_ov.setdefault(key, [w._xm['i'], -9.0]); ov[1] = max(ov[1], -al)
        if fam == 'obs' and det is None and any(x['type'] in ('collision_car', 'collision_obj', 'collision_ped', 'off_route') for x in w.events[n_ev:]):
            ev = [x for x in w.events[n_ev:] if x['type'] != 'note'][0]
            bp = mp.paths[mp.ego['bypass']]; s_b, lat = bp.project(np.array([w.ego['x'], w.ego['y']]))
            # lat > 0 = left of the bypass path (towards / into the oncoming lane), < 0 = right (towards the obstacle)
            static_hit = ev['type'] == 'collision_obj'
            det = dict(event=ev['type'], other=ev.get('other'), lat_bypass=round(float(lat), 2), on_bypass=w.route is bp,
                       cause='under' if (static_hit or (ev['type'] == 'collision_car' and lat < 0)) else 'over')
        if done:
            break
    m = w.metrics()
    if fam == 'clo':
        det = dict(kind={'alt': 'reroute', 'turn': 'turnaround'}.get(w.rerouted, 'unseen'))
        if rev_ov:   # cyc10: overshoot (m, + = past the cusp) of the last reverse segment and the max over reverse segments
            lst = max(rev_ov.values(), key=lambda x: x[0])
            det.update(ov_last=round(lst[1], 3), ov_max=round(max(x[1] for x in rev_ov.values()), 3), n_rev=len(rev_ov))
    tags = list(mp.tags)
    if fam == 'clo':
        tags = ['도로 통제'] + (['경로 재탐색'] if w.rerouted == 'alt' else ['막다른 길 · 후진 방향전환'] if w.rerouted == 'turn' else ['통제 못 봄'])
    if fam == 'rot' and any(ev.get('label', '').startswith('진출') for ev in w.events):
        tags.append('한 바퀴 더')
    if m['reverse_m'] > 0.5 and '후진' not in ' '.join(tags):
        tags.append('후진')
    for ev in w.events:
        if ev['type'] == 'note':
            marks.append(dict(t=ev['t'], kind='danger', label=ev['label']))
        elif ev['type'] == 'danger':
            marks.append(dict(t=ev['t'], kind='danger2', label=ev['label']))
        else:
            lab = {'collision_car': '충돌', 'collision_ped': '보행자 충돌', 'collision_obj': '물체 충돌', 'off_route': '경로 이탈', 'stop_viol': '일시정지 위반'}.get(ev['type'], ev['type'])
            if ev.get('fault') is not None:
                lab += ' (자차 과실)' if ev['fault'] else ' (피할 수 없음)'
            marks.append(dict(t=ev['t'], kind='bad', label=lab))
    ctx = None
    if outcome(m) != 'ok':
        e = w.ego
        ctx = dict(mode=w.mode, s=round(e['s'], 1), v=round(e['v'], 2), route=w.route.name, turn_pending=w.turn_pending,
                   events=[x for x in w.events if x['type'] != 'note'][-2:])
    res = dict(fam=fam, seed=seed, held=held, m=m, out=outcome(m), tags=tags, params=mp.params, ctx=ctx, det=det, sec=round(time.time() - t0, 1))
    if record:
        res['ep'] = dict(static=static_json(mp), drivers=dict(expert=dict(metrics=m, events=[x for x in w.events if x['type'] != 'note'],
                                                                          goal=w.route.pos(w.route.s_goal).round(2).tolist(), frames=frames,
                                                                          marks=sorted(marks, key=lambda k: k['t']), turns=[int(mp.paths[mp.ego['route']].turn)])))
    return res


NIGHT_SETS = ['orig', 'tee', 'skew', 'narrow', 'double', 'curve', 'pers']
_ne = None


def _night_init(night_dir):
    global _ne
    sys.path.insert(0, os.path.abspath(night_dir))
    import night_eval
    import student_s
    student_s.patch_planners()
    _ne = night_eval


def _night_job(a):
    return _ne.job(a)


def eval_student(a):
    ckpt = a.student or None; name = a.name
    fn = f'data/eval_s/{name}.json'; os.makedirs('data/eval_s', exist_ok=True)
    out = json.load(open(fn, encoding='utf-8')) if os.path.exists(fn) else dict(name=name, ckpt=ckpt, sets={})
    out.setdefault('created', time.strftime('%Y-%m-%d %H:%M:%S'))
    out.update(ckpt=ckpt, updated=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_x10',
               flags=dict(EXPERT_FIX10=scen.EXPERT_FIX10, EXPERT_A10=scen.EXPERT_A10, CTRL_FIX9=scen.CTRL_FIX9, EXPERT_FIX11=scen.EXPERT_FIX11, UNS_WIDE12=scen.UNS_WIDE12, ALLWAY13=scen.ALLWAY13, UNS_CTRL13=scen.UNS_CTRL13, code13='drive_sim_x13'))
    t0 = time.time()
    if a.suite in ('scen', 'all'):
        sfx = '' if a.scen_seed0 == 900000 else '_test'   # 900000.. dev; 900050..099 dev since cycle 2 (diagnosed + ranges chosen); 900100..299 = final (final_eval.sh)
        jobs = [(f, a.scen_seed0 + i, True, False, ckpt) for f in a.fams.split(",") for i in range(a.n_scen)]
        with Pool(a.procs) as p:
            res = p.map(run, jobs, chunksize=1)
        for f in a.fams.split(","):
            rows = [dict(seed=r['seed'], out=r['out'], m={k: float(r['m'][k]) for k in KEYS if k in r['m']}, tags=r['tags'], ctx=r['ctx'], det=r.get('det'))
                    for r in res if r['fam'] == f]
            o = [r['out'] for r in rows]
            sm = dict(n=len(rows), seed0=a.scen_seed0, success=o.count('ok') / len(rows), **{k: o.count(k) / len(rows) for k in ('fault', 'unavoid', 'off', 'red', 'timeout')})
            # ALL collisions (the scen fault rule is crude: moving >= 0.5 m/s = at fault unless rear-ended) -> compare coll_any across suites
            sm['coll_any'] = sm['fault'] + sm['unavoid']; sm['coll_fault'] = sm['fault']
            sm['coll_obj'] = sum(r['m'].get('collision_obj', 0) > 0 for r in rows) / len(rows)
            if f == 'clo':   # dead-end: reroute (barrier seen before the junction) vs turnaround (3-point turn) success, separately
                for kd in ('reroute', 'turnaround', 'unseen'):
                    rr = [r for r in rows if (r['det'] or {}).get('kind') == kd]
                    sm[kd] = f"{sum(r['out'] == 'ok' for r in rr)}/{len(rr)}"
            if f == 'obs':   # obstacle failures: under-avoid (hit the obstacle side) vs over-avoid (off route / oncoming side)
                for cs in ('under', 'over'):
                    sm['fail_' + cs] = sum((r['det'] or {}).get('cause') == cs for r in rows) / len(rows)
            out['sets']['scen_' + f + sfx] = dict(per_seed=rows, summary=sm)
        print('scen done', f'{time.time() - t0:.0f}s', flush=True)
    if a.suite in ('night', 'all'):
        _night_init(a.night_dir); ne = _ne
        sets = [(st, list(ss)[:a.night_n] if a.night_n else ss) for st, ss in ne.SETS if st in a.night_sets.split(',')]   # --night_n: smoke tests only
        jobs = [(st, s, name if ckpt else 'expert', ckpt) for st, ss in sets for s in ss]
        res = {st: [] for st, _ in sets}
        with Pool(a.procs, initializer=_night_init, initargs=(a.night_dir,)) as p:
            for st, s, row in p.imap_unordered(_night_job, jobs, chunksize=2):
                res[st].append(row)
        ref = None
        rp = os.path.join(a.night_dir, 'eval', 'r4.json')
        if os.path.exists(rp):
            ref = json.load(open(rp, encoding='utf-8'))['sets']
        for st in res:
            rows = sorted(res[st], key=lambda r: r['seed']); s = ne.summ(rows); s['coll_any'] = s['coll_fault'] + s['coll_unavoid']
            rs = {r['seed']: r for r in ref[st]['per_seed']} if ref and st in ref else {}
            if rs and all(r['seed'] in rs for r in rows):
                refrows = [rs[r['seed']] for r in rows]
                s['vs_r4_fault'] = ne.paired(refrows, rows, 'fault'); s['vs_r4_fail'] = ne.paired(refrows, rows, 'fail')
                s['r4_success'] = ne.summ(refrows)['success']
                s['same_outcome_as_r4'] = sum(ne.outcome(x['m']) == ne.outcome(y['m']) for x, y in zip(refrows, rows)) / len(rows)
            if False:
                s['vs_r4_fault'] = ne.paired(ref[st]['per_seed'], rows, 'fault'); s['vs_r4_fail'] = ne.paired(ref[st]['per_seed'], rows, 'fail')
                s['r4_success'] = ref[st]['summary']['success']
            out['sets'][st] = dict(per_seed=rows, summary=s)
        print('night done', f'{time.time() - t0:.0f}s', flush=True)
    json.dump(out, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
    print('EVAL', name, json.dumps({st: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out['sets'][st]['summary'].items()
                                         if k in ('n', 'success', 'coll_any', 'coll_fault', 'timeout', 'r4_success', 'vs_r4_fail', 'reroute', 'turnaround', 'fail_under', 'fail_over')} for st in out['sets']},
                                   ensure_ascii=False), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', default=None, help="checkpoint -> student eval mode ('' = expert on the eval seeds)")
    ap.add_argument('--name', default='')
    ap.add_argument('--suite', default='all', choices=['scen', 'night', 'all'])
    ap.add_argument('--n_scen', type=int, default=50)
    ap.add_argument('--scen_seed0', type=int, default=900000, help='900000, 900050 = dev sets; 900100 = final frozen test (final_eval.sh)')
    ap.add_argument('--night_dir', default='../drive_sim/night')
    ap.add_argument('--night_sets', default=','.join(NIGHT_SETS))
    ap.add_argument('--night_n', type=int, default=0)
    ap.add_argument('--fams', default=','.join(scen.FAMILIES))
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--held', type=int, default=-1, help='-1 both, 0 train only, 1 held-out only')
    ap.add_argument('--export', type=int, default=0)
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--out', default='data/scen_smoke.json')
    a = ap.parse_args()
    t0 = time.time()
    if a.student is not None:
        eval_student(a); sys.exit(0)
    hs = [False, True] if a.held < 0 else [bool(a.held)]
    jobs = [(f, (a.seed0 if not h else 900000 + a.seed0) + i, h, bool(a.export)) for f in a.fams.split(',') for h in hs for i in range(a.n)]
    with Pool(a.procs) as p:
        res = p.map(run, jobs, chunksize=1)
    summ = {}
    for r in res:
        k = r['fam'] + ('_h' if r['held'] else '')
        s = summ.setdefault(k, dict(n=0, ok=0, outs={}, fails=[]))
        s['n'] += 1; s['ok'] += r['out'] == 'ok'; s['outs'][r['out']] = s['outs'].get(r['out'], 0) + 1
        if r['out'] != 'ok':
            s['fails'].append(dict(seed=r['seed'], out=r['out'], tags=r['tags'], params=r['params'], ctx=r['ctx']))
        print(k, r['seed'], r['out'], r['tags'], {x: round(r['m'][x], 2) for x in ('steps', 'avg_speed', 'reverse_m', 'speeding')}, f"{r['sec']}s",
              r['ctx'] or '', flush=True)
    print(json.dumps({k: dict(n=v['n'], ok=v['ok'], outs=v['outs']) for k, v in summ.items()}, ensure_ascii=False))
    os.makedirs('data', exist_ok=True)
    old = json.load(open(a.out, encoding='utf-8')) if os.path.exists(a.out) else {}
    old.update({k: dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seeds=[r['seed'] for r in res if r['fam'] + ('_h' if r['held'] else '') == k], **v) for k, v in summ.items()})
    json.dump(old, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    if a.export:
        os.makedirs('data/ui_scen', exist_ok=True)
        catp = 'data/ui_scen/catalog.json'
        cat = json.load(open(catp, encoding='utf-8')) if os.path.exists(catp) else dict(rows=[])
        keys = {(r['fam'], r['held']) for r in res}
        rows = [x for x in cat['rows'] if (x['fam'], x['held']) not in keys]
        for r in res:
            mk = r['fam'] + ('_h' if r['held'] else '')
            fn = f"data/ui_scen/ep_{mk}_{r['seed']}.json"
            json.dump(dict(map=mk, seed=r['seed'], scen=scen.SCEN_KO[r['fam']], **r['ep']), open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
            rows.append(dict(map=mk, fam=r['fam'], held=r['held'], seed=r['seed'], scen=scen.SCEN_KO[r['fam']], tags=r['tags'], out=dict(expert=r['out']),
                             file=fn, turns=r['ep']['drivers']['expert']['turns'], label=r['ep']['static']['label']))
        fams = scen.FAMILIES
        maps_ = []
        for f in fams:
            for h in (False, True):
                if any(x['fam'] == f and x['held'] == h for x in rows):
                    maps_.append(dict(key=f + ('_h' if h else ''), label=scen.SCEN_KO[f] + (' · 시험' if h else ''), static=None))
        cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['expert'], driver_ko=dict(expert='선생님'), maps=maps_,
                   scen=[scen.SCEN_KO[f] for f in fams], rows=sorted(rows, key=lambda x: (fams.index(x['fam']), x['held'], x['seed'])),
                   note='특수 상황 시나리오 (선생님=규칙 기반 전문가만, 학생은 아직 재학습 전). 시험 = 학습에서 뺀 파라미터.')
        json.dump(cat, open(catp, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print(f'total {time.time() - t0:.0f}s')
