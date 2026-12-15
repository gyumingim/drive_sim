"""d1 data generator (gen_s.py layout + future-position labels + d1 job kinds). Labels = the expert of THIS code copy (fixed expert after rebase).
Modes (--mode):
  std   like gen_s.py: src per seed (map / scen family incl. 'uny'), expert drives (DART level) or --policy drives (DAgger; several
        policies comma-separated -> seed % n picks one). --pmix train -> NPC personalities (d1world.PMIX_TRAIN), --dis 1 -> distractors.
  mine  --jobs JSON list of [fam, seed, ctrl] (failure seeds found by d1mine.py); --variants V jittered variants each (d1world jitter);
        --policy drives (DAgger), expert labels.
  cf    counterfactual pairs at intersections: rollouts (expert DART or --policy) on uns / uny / rot; every --cf_every steps near the
        junction one decision factor is changed on a COPY of the world (other car arrives +-0.5..1.5 s, pedestrian enters or not,
        all-way-stop arrival order swapped); if the expert plan flips go <-> wait, BOTH states are stored (cf_pair id, cf_side 0/1).
Extra keys per sample: fut (24,4) world xy of every observed car slot at +1 s / +2 s (ground truth), fut_m (24,2); aw (all-way stop map);
cf_pair, cf_side, cf_kind (-1 / 0 for non-cf samples); pers (1 if the map runs NPC personalities).
python d1gen.py --mode std --episodes 400 --seed0 6000000000 --fams uns,rot --out data/x.npz --procs 4"""
import argparse, copy, json, math, os, sys, time
import numpy as np
from multiprocessing import Pool
import sim, maps, scen, gen_g, gen_s
import d1world
from d1world import DWorld, car_ids, make_map
from gen_g import C_MAX, R_MAX

KEYS = gen_g.KEYS + ['objs', 'obj_m', 'src', 'man', 'nav', 'sdone', 'fut', 'fut_m', 'aw', 'cf_pair', 'cf_side', 'cf_kind', 'pers', 'cext', 'eext']
STUCK_CUT = int(os.environ.get('STUCK_CUT', '200'))
CF_KINDS = ['time', 'ped', 'order']
_nets = {}


def _net(path):
    if path not in _nets:
        import torch
        from model import load_student
        torch.set_num_threads(1); _nets[path] = load_student(path)
    return _nets[path]


def plan_len(wps):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], wps]), axis=0), axis=1).sum())


def _world(src, seed, level, pmix, dis, jitter, ctrl, mapgen=''):
    if src == 'map':
        mp = __import__('maps_s1').random_map_s1(seed) if mapgen == 's1' else maps.random_map(seed)   # s1: signalised Y / 5-way kinds
        w = maps.GWorld(mp, seed, dart=level, pmix=gen_g.PMIX, defensive=True)
        lp, lt, lm = maps.lane_chunks_g(mp); sp, sh, sl = maps.sig_static_g(mp)
        return w, mp, (lp, lt, lm, sp, sh, sl), maps.expert_plan_g, gen_s.sample_map, mp.note, 0
    mp = make_map(src, seed, held=False, ctrl=ctrl)
    w = DWorld(mp, seed, dart=level, pmix=pmix, dis=dis, jitter=jitter)
    lp, lt, lm = scen.lane_chunks_s(mp)
    z = (np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    aw = int(mp.params.get('ctrl') == 'allstop')
    return w, mp, (lp, lt, lm) + z, scen.expert_plan_s, gen_s.sample_scen, src, aw


def _gt(w):
    return {c['id']: (float(c['p'][0]), float(c['p'][1])) for c in w.cars}


def _fill_fut(ids_list, steps, gt_hist):
    n = len(ids_list); fut = np.zeros((n, 24, 4), np.float32); fm = np.zeros((n, 24, 2), np.uint8)
    for i, (ids, st) in enumerate(zip(ids_list, steps)):
        for h, dt in enumerate((10, 20)):
            t = st + dt
            if st < 0 or t >= len(gt_hist):
                continue
            G = gt_hist[t]
            for j, cid in enumerate(ids):
                if cid >= 0 and cid in G:
                    fut[i, j, 2 * h:2 * h + 2] = G[cid]; fm[i, j, h] = 1
    return fut, fm


# ---------------------------------------------------------------- counterfactual probes
def _copy(w):
    return copy.deepcopy(w, memo={id(w.mp): w.mp})


def _conflict_cars(w):
    """perceived cars whose path conflicts with the ego route in the current zone, nearest first."""
    r = w.route; out = []
    for c in w.perc_cars:
        cr = c.get('r')
        if cr is None or getattr(cr, 'zones', None) is None:
            continue
        ks = [k for k in w.mp.conf(r, cr) if k['a0'] > w.ego['s']]
        if ks:
            out.append((math.hypot(c['p'][0] - w.ego['x'], c['p'][1] - w.ego['y']), c['id']))
    return [i for _, i in sorted(out)]


def _refresh(w2, cid=None):
    if cid is not None:
        w2.trk_c.pop(cid, None)
    w2.perceive()


def _cand_time(w, g, cid):
    """the conflicting car as if it had arrived dt earlier/later (|dt| 0.5-1.5 s); stopped/slow cars move at ~3 m/s equivalent."""
    dts = [s * x for x in (0.5, 0.75, 1.0, 1.25, 1.5) for s in (1, -1)]; g.shuffle(dts)
    for dt in dts:
        w2 = _copy(w); c = next((x for x in w2.cars if x['id'] == cid), None)
        if c is None:
            return
        s_new = float(np.clip(c['s'] + max(c['v'], 3.0) * dt, 0.0, c['r'].length - 2.0)); p = c['r'].pos(s_new)
        if any(np.linalg.norm(q['p'] - p) < CAR_GAP for q in w2.cars if q is not c) or math.hypot(p[0] - w2.ego['x'], p[1] - w2.ego['y']) < 5.5:
            continue
        c['s'] = s_new; c['p'] = p; c['yaw'] = float(c['r'].heading(s_new))
        if cid in w2.t_arr and w2.t_arr[cid][1] is not None:
            w2.t_arr[cid] = (w2.t_arr[cid][0], w2.t_arr[cid][1] - dt)
        _refresh(w2, cid)
        yield w2


def _cand_ped(w, g):
    mine = [p for p in w.peds if not p.get('dis')]
    for p in mine:   # pedestrian present -> absent
        w2 = _copy(w); w2.peds = [q for q in w2.peds if q['id'] != p['id']]; w2.trk_p = {}; _refresh(w2); yield w2
    cws = [cw for cw in w.mp.crosswalks if math.hypot(cw['c'][0] - w.ego['x'], cw['c'][1] - w.ego['y']) < 30]
    for cw in cws:   # absent -> a pedestrian entering this crosswalk (from either side, a few start points)
        for sg in (1.0, -1.0):
            for fr in (0.0, 0.15, 0.3):
                w2 = _copy(w); spd = float(g.uniform(1.1, 1.6)); al = np.asarray(cw['along'], float)
                w2._add_ped(np.asarray(cw['c'], float) - sg * cw['half'] * al * (1 - 2 * fr), sg * al * spd, 2 * cw['half'] * (1 - fr))
                _refresh(w2); yield w2


def _cand_order(w, cid):
    a, b = w.t_arr.get(0), w.t_arr.get(cid)
    if a is None or b is None or a[1] is None or b[1] is None:
        return
    w2 = _copy(w)
    w2.t_arr[0] = (a[0], b[1]); w2.t_arr[cid] = (b[0], a[1] + (0.5 if abs(a[1] - b[1]) < 0.05 else 0.0))
    yield w2


def cf_probe(w, g, flips):
    """One counterfactual factor (random kind among the applicable ones); candidate copies are tried until the expert decision flips.
    Returns (kind, w2, plan2) or (kind, None, None) if no candidate flipped, or None if nothing applicable."""
    cc = _conflict_cars(w); kinds = []
    if cc:
        kinds.append('time')
    if w.mp.crosswalks:
        kinds.append('ped')
    if w.mp.params.get('ctrl') == 'allstop' and cc and 0 in w.t_arr:
        kinds.append('order')
    if not kinds:
        return None
    k = kinds[int(g.integers(len(kinds)))]
    gen = _cand_time(w, g, cc[0]) if k == 'time' else (_cand_ped(w, g) if k == 'ped' else _cand_order(w, cc[0]))
    for n, w2 in enumerate(gen):
        if n >= 12:
            break
        ok, p2 = flips(w2)
        if ok:
            return k, w2, p2
    return k, None, None


class DPert:
    """BASE2 (2026-12-14): perturbation of the DRIVEN plan in DAgger rollouts (labels stay = expert). Per episode mode (rng of seed):
    0 none; 1 stall/creep near junction lines (forced stop 2-8 s or 30%-speed creep 2-6 s, then released before the line);
    2 = 1 + DART-style low-frequency lateral offset (OU, sd ~0.35 m) on the driven waypoints. Gives 'stopped but should go', creep, stall states."""
    def __init__(self, seed, src):
        self.g = np.random.default_rng(int(seed) * 13 + 777_001); self.mode = int(self.g.integers(0, 3)); self.src = src
        self.stall = 0; self.creep = 0; self.n_ev = 0; self.off = 0.0

    def act(self, w, act):
        if self.mode == 0:
            return act
        a = np.array(act, np.float64, copy=True)
        if self.stall > 0:
            self.stall -= 1; return np.zeros_like(a)
        if self.creep > 0:
            self.creep -= 1; a *= 0.3
        elif self.n_ev < 3 and getattr(w, 'mode', 'drive') == 'drive':
            nd = scen.nav_cmd(w)[1] if self.src != 'map' else (8.0 if self.g.uniform() < 0.3 else 99.0)
            if 1.0 < nd < 14.0 and abs(w.ego['v']) > 0.5 and self.g.uniform() < 0.04:
                self.n_ev += 1
                if self.g.uniform() < 0.65:
                    self.stall = int(self.g.integers(20, 81)); return np.zeros_like(a)
                self.creep = int(self.g.integers(20, 61)); a *= 0.3
        if self.mode == 2:
            self.off += -0.05 * self.off + 0.08 * self.g.standard_normal()
            a[:, 1] += np.clip(self.off, -0.8, 0.8) * np.linspace(0.3, 1.0, len(a))
        return a


CAR_GAP = sim.CAR_L + 1.0


def run(args):
    try:
        return _run(args)
    except Exception as e:
        import traceback
        return dict(error=repr(e)[:300], trace=traceback.format_exc()[-1500:], job=list(map(str, args)))


def _run(args):
    J = args
    src, seed, level, policy, pmix, dis, jitter, ctrl, flags, mode = (J[k] for k in ('src', 'seed', 'level', 'policy', 'pmix', 'dis', 'jitter', 'ctrl', 'flags', 'mode'))
    sim.DEADZONE = 0.5
    for k, v in (flags or {}).items():
        setattr(scen, k, v)
    w, mp, tabs, expert, samp, kind, aw = _world(src, seed, 0.0 if policy else level, pmix, dis, jitter, ctrl, J.get('mapgen', ''))
    lp, lt, lm, sp, sh, sl = tabs
    assert len(lp) <= C_MAX and len(lm) <= R_MAX, (src, len(lp), len(lm))
    assert src != 'map' or (len(mp.A) <= gen_g.A_MAX and len(sp) <= 2 * gen_g.A_MAX), ('A_MAX overflow', len(mp.A))   # s1: never truncate
    net = _net(policy) if policy else None
    out = {k: [] for k in KEYS}; ids_l, st_l, gt_hist = [], [], [_gt(w)]
    g = np.random.default_rng(int(seed) * 7 + 424_242 + 1_000 * int((jitter or {}).get('seed', 0)))
    pert = gen_s.Pert15(seed) if (J.get('pert15') and src == 'clo') else None
    dpert = DPert(seed, src) if (J.get('dpert') and policy) else None
    still = 0; cut = False; ncf = dict(tried=0, flipped=0, by_kind={k: [0, 0] for k in CF_KINDS}); pair = 0

    def put(wx, wps, side=-1, pid=-1, ck=-1):
        for k, v in samp(wx, lp).items():
            out[k].append(v)
        out['wps'].append(wps.astype(np.float32)); out['aw'].append(np.int8(aw)); out['pers'].append(np.int8(bool(pmix)))
        out['cf_pair'].append(np.int64(pid)); out['cf_side'].append(np.int8(side)); out['cf_kind'].append(np.int8(ck))
        ids = car_ids(wx) if src != 'map' else car_ids_map(wx); ce, ee = d1world.ext_feats(wx, ids)
        out['cext'].append(ce.astype(np.float16)); out['eext'].append(ee)
        ids_l.append(ids); st_l.append(len(gt_hist) - 1 if side != 1 else -10**9)

    while True:
        wps = expert(w)
        if mode != 'cf':
            if w.step_i % J['every'] == 0:
                put(w, wps)
        else:
            nd = scen.nav_cmd(w)[1] if src != 'map' else 99
            if w.mode == 'drive' and -1.5 < nd < 12 and w.step_i % J['cf_every'] == 0 and abs(w.ego['v']) < 4:
                def flips(w2, L1=plan_len(wps)):
                    p2 = expert(w2); L2 = plan_len(p2)
                    return (min(L1, L2) < 0.4 * max(L1, L2) and abs(L1 - L2) > 2.0), p2   # go <-> wait/brake flip
                pr = cf_probe(w, g, flips)
                if pr is not None:
                    kd, w2, w2ps = pr; ncf['tried'] += 1; ncf['by_kind'][kd][0] += 1
                    if w2 is not None:
                        ncf['flipped'] += 1; ncf['by_kind'][kd][1] += 1; pid = int(seed) * 1000 + pair; pair += 1
                        put(w, wps, 0, pid, CF_KINDS.index(kd)); put(w2, w2ps, 1, pid, CF_KINDS.index(kd))
        act = __import__('student_s').plan_s(net, w) if net is not None else wps
        if pert is not None:
            act = pert.act(w, act)
        if dpert is not None:
            act = dpert.act(w, act)
        if w.step(act):
            break
        gt_hist.append(_gt(w))
        still = still + 1 if abs(w.ego['v']) < 0.3 else 0
        if STUCK_CUT and still >= STUCK_CUT:
            cut = True; break
    if not out['wps']:
        res = {k: np.zeros((0,) + (np.asarray(v).shape if False else ()), np.float32) for k, v in out.items()}
        return None, None, dict(w.metrics(), stuck_cut=int(cut), cf=ncf, n=0), aw
    fut, fm = _fill_fut(ids_l, st_l, gt_hist)
    res = {k: np.stack(v) for k, v in out.items() if k not in ('fut', 'fut_m')}
    res['fut'] = fut; res['fut_m'] = fm
    tab = dict(lane_pts=np.asarray(lp, np.float32), lane_type=lt, route_mask=lm, sig_pos=sp, sig_head=sh, sig_left=sl, kind=kind)
    if len(maps._TOK) > 50:
        maps._TOK.clear()
    m = w.metrics(); m['stuck_cut'] = int(cut); m['cf'] = ncf; m['n'] = len(res['wps'])
    if isinstance(w, DWorld):
        m['n_dis'] = w.n_dis
    return res, tab, m, aw


def car_ids_map(w, car_r=90.0, max_cars=24):
    src = w.perc_cars if hasattr(w, 'perc_cars') else w.cars
    out = np.full(max_cars, -1, np.int64)
    if not src:
        return out
    xy = np.array([w.ego['x'], w.ego['y']]); C = np.array([[c['p'][0], c['p'][1]] for c in src])
    d = np.linalg.norm(C - xy, axis=1); o = [i for i in np.argsort(d) if d[i] < car_r][:max_cars]
    out[:len(o)] = [src[i].get('id', -1) for i in o]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='std', choices=['std', 'mine', 'cf'])
    ap.add_argument('--episodes', type=int, default=400); ap.add_argument('--seed0', type=int, default=6_000_000_000)
    ap.add_argument('--every', type=int, default=2); ap.add_argument('--cf_every', type=int, default=3)
    ap.add_argument('--levels', default='0,0.5,1.0'); ap.add_argument('--map_frac', type=float, default=0.0)
    ap.add_argument('--fams', default='uns'); ap.add_argument('--policy', default='')
    ap.add_argument('--pmix', default=''); ap.add_argument('--dis', type=int, default=0)
    ap.add_argument('--flags', default='{}', help='scen module flags per job, json, e.g. {"UNS_WIDE12": true}')
    ap.add_argument('--ctrl_aw', type=float, default=0.0, help='share of uns/uny episodes forced to all-way stop')
    ap.add_argument('--jobs', default=''); ap.add_argument('--variants', type=int, default=30)
    ap.add_argument('--pert15', type=int, default=0, help='cyc15 post-turnaround stop perturbations of the ROLLOUT (clo); labels = expert')
    ap.add_argument('--dpert', type=int, default=0, help='BASE2: stall/creep/lateral-noise perturbation of the driven plan (policy rollouts only)')
    ap.add_argument('--clo_far', type=int, default=0, help='clo seeds restricted to the far (dead end -> turnaround) variant')
    ap.add_argument('--mapgen', default='', help="s1: 's1' -> src='map' episodes use maps_s1.random_map_s1 (signalised Y / 5-way)")
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args(); t0 = time.time()
    import sets_e1
    miss = [f for f in sets_e1.FLAGS if os.environ.get(f) != '1']
    if miss and os.environ.get('D1_ALLOW_OLD') != '1':
        print('d1 data must use the e1 EVAL-R2 config (all fixes on); flags off:', miss, flush=True); sys.exit(4)
    lv = [float(x) for x in a.levels.split(',')]; fams = a.fams.split(','); pols = [p for p in a.policy.split(',') if p]
    pmix = dict(train=d1world.PMIX_TRAIN, eval=d1world.PMIX_EVAL).get(a.pmix) if a.pmix else None
    flags = json.loads(a.flags)
    jobs = []
    if a.mode == 'mine':
        src_jobs = json.load(open(a.jobs))
        for i, (fam, seed, ctrl) in enumerate(src_jobs):
            for v in range(a.variants):
                jobs.append(dict(src=fam, seed=int(seed), level=0.0, policy=pols[(i * a.variants + v) % len(pols)] if pols else '', pmix=pmix,
                                 dis=None, jitter=dict(seed=v + 1, ds=3.0, dv=0.15, dens=0.1), ctrl=ctrl, flags=flags, mode='std', every=a.every, cf_every=a.cf_every))
    else:
        sl = []; s = a.seed0
        while len(sl) < a.episodes:
            if not a.clo_far or make_map('clo', s).params['variant'] == 'far':
                sl.append(s)
            s += 1
        for s in sl:
            src = 'clo' if a.clo_far else gen_s.src_of(s, a.map_frac, fams)
            ctrl = 'allstop' if (src in ('uns', 'uny') and np.random.default_rng(s + 91_000).uniform() < a.ctrl_aw) else ''
            dis = None
            if a.dis:
                gd = np.random.default_rng(s + 92_000)
                dis = dict(seed=1, park=int(gd.integers(0, 4)), cone=int(gd.integers(0, 3)), leave=int(gd.integers(0, 3)), walk=int(gd.integers(0, 4)))
            jobs.append(dict(src=src, seed=s, level=lv[s % len(lv)], policy=pols[s % len(pols)] if pols else '', pmix=pmix if src != 'map' else None,
                             dis=dis if src != 'map' else None, jitter=None, ctrl=ctrl, flags=flags, mode=a.mode, every=a.every, cf_every=a.cf_every, pert15=a.pert15, dpert=a.dpert, mapgen=a.mapgen))
    E = len(jobs)
    D = {k: [] for k in KEYS}; ep, mi, var = [], [], []
    M = dict(lane_pts=np.zeros((E, C_MAX, 10, 2), np.float32), lane_type=np.zeros((E, C_MAX), np.int8),
             route_mask=np.zeros((E, R_MAX, C_MAX), np.uint8), sig_pos=np.zeros((E, 2 * gen_g.A_MAX, 2), np.float32),
             sig_head=np.zeros((E, 2 * gen_g.A_MAX), np.float32), sig_left=np.zeros((E, 2 * gen_g.A_MAX), np.float32),
             sig_valid=np.zeros((E, 2 * gen_g.A_MAX), np.uint8), lane_valid=np.zeros((E, C_MAX), np.uint8))
    by_src, skipped, cf_tot, ndis = {}, [], dict(tried=0, flipped=0, by_kind={k: [0, 0] for k in CF_KINDS}), []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap(run, jobs, chunksize=2)):
            if isinstance(r, dict):
                skipped.append(r); print('SKIPPED episode', r['job'][:3], r['error'], flush=True); continue
            d, tab, m, aw = r
            cf = m.pop('cf', None)
            if cf:
                cf_tot['tried'] += cf['tried']; cf_tot['flipped'] += cf['flipped']
                for k in CF_KINDS:
                    cf_tot['by_kind'][k][0] += cf['by_kind'][k][0]; cf_tot['by_kind'][k][1] += cf['by_kind'][k][1]
            if 'n_dis' in m:
                ndis.append(m.pop('n_dis'))
            by_src.setdefault(jobs[i]['src'], []).append(m)
            if d is None:
                continue
            for k in KEYS:
                D[k].append(d[k])
            n = len(d['wps']); ep += [jobs[i]['seed']] * n; mi += [i] * n; var += [(jobs[i]['jitter'] or {}).get('seed', 0)] * n
            C, R, S_ = len(tab['lane_pts']), len(tab['route_mask']), len(tab['sig_pos'])
            M['lane_pts'][i, :C] = tab['lane_pts']; M['lane_type'][i, :C] = tab['lane_type']; M['lane_valid'][i, :C] = 1
            M['route_mask'][i, :R, :C] = tab['route_mask']
            if S_:
                M['sig_pos'][i, :S_] = tab['sig_pos']; M['sig_head'][i, :S_] = tab['sig_head']; M['sig_left'][i, :S_] = tab['sig_left']; M['sig_valid'][i, :S_] = 1
            if (i + 1) % 200 == 0:
                print(f'{i + 1}/{E} episodes, {time.time() - t0:.0f}s', flush=True)
    if not D['wps']:
        print('NO SAMPLES', flush=True); sys.exit(4)
    out = {k: np.concatenate(v) for k, v in D.items()}
    out['episode'] = np.array(ep, np.int64); out['map'] = np.array(mi, np.int32); out['variant'] = np.array(var, np.int16)
    out.update({'tab_' + k: v for k, v in M.items()})
    np.savez(a.out, **out)
    agg = {s: dict(n=len(ms), **{k: round(float(np.mean([m[k] for m in ms])), 4) for k in ('completed', 'collision_car', 'collision_ped', 'timeout', 'coll_fault', 'stuck_cut')
                                 if all(k in m for m in ms)}) for s, ms in by_src.items()}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code=os.path.basename(os.path.dirname(os.path.abspath(__file__))), argv=sys.argv, mode=a.mode, mapgen=a.mapgen,
                episodes=E, samples=int(len(out['wps'])), policy=pols, pmix=pmix, dis=a.dis, flags=flags, ctrl_aw=a.ctrl_aw, levels=lv, fams=fams, map_frac=a.map_frac,
                stuck_cut=STUCK_CUT, driver_metrics_by_src=agg, samples_by_src={str(k): int((out['src'] == k).sum()) for k in np.unique(out['src'])},
                aw_samples=int(out['aw'].sum()), fut_valid_frac=[round(float(out['fut_m'][..., h].sum() / max(1, out['car_m'].sum())), 4) for h in (0, 1)],
                cf=cf_tot, n_dis_mean=({k: round(float(np.mean([x[k] for x in ndis])), 2) for k in ndis[0]} if ndis else None),
                expert_flags=dict(EXPERT_FIX11=scen.EXPERT_FIX11, UNS_WIDE12=scen.UNS_WIDE12, ALLWAY13=scen.ALLWAY13, CTRL_FIX9=scen.CTRL_FIX9,
                                  E1={k: getattr(scen, k) for k in dir(scen) if k.startswith('EXPERT_FIX_E1') or k.startswith('D1_')}, maps_E1={k: getattr(maps, k) for k in dir(maps) if k.startswith('EXPERT_FIX_E1')}),
                evalr2_config_sha=__import__('sets_e1').digest(__import__('sets_e1').EVAL_R2)[0],
                jobs_file=a.jobs or None, seed_list=sorted({j['seed'] for j in jobs}), skipped=skipped, seconds=round(time.time() - t0, 1))
    json.dump(info, open(a.out.replace('.npz', '_info.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: info[k] for k in ('samples', 'samples_by_src', 'driver_metrics_by_src', 'cf', 'fut_valid_frac', 'seconds')}, default=str), flush=True)


if __name__ == '__main__':
    main()
