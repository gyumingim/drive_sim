"""s1 data: mix of (a) r4-style procedural maps + personalities (gen_g: maps.random_map, PMIX / GEN_PMIX switch, defensive
expert) and (b) the 6 special-situation families (scen.py, TRAINING parameter ranges only, held=False).
Same file layout as gen_g.py plus: objs (K,7) / obj_m (K,) perceived static objects, cmd 0..3 (3 = turn-around),
own 0..3 (3 = no signal), signed ego speed, src (-1 map, 0..5 family index in scen.FAMILIES), man (1 = turn-around mode).
policy='' -> expert drives (DART level per episode); policy=ckpt -> the scen student drives, the expert labels (DAgger).
python gen_s.py --episodes 3000 --seed0 1000000 --map_frac 0.5 --out data/s1_d0.npz --procs 8"""
import argparse, json, time, os, math
import numpy as np
from multiprocessing import Pool
import sim, maps, scen
import gen_g
from gen_g import C_MAX, R_MAX, A_MAX, N_LANE

DUAL10 = os.environ.get('DUAL10', '0') == '1'   # cyc10: also store the cusp-approach expert label (scen.EXPERT_FIX10) as 'wps_fix10'
DUAL11 = os.environ.get('DUAL11', '0') == '1'   # cyc11: also store the stop-sign-margin expert label (scen.EXPERT_FIX11) as 'wps_fix11'
PERT14 = os.environ.get('PERT14', '0') == '1'   # cyc14: DART-style stop-line perturbations of the ROLLOUT action only (labels = expert)
PERT15 = os.environ.get('PERT15', '0') == '1'   # cyc15: post-turnaround stop-line only: late braking (released while a stop is still possible) + creep past the line (repeatable)
CLO_FAR15 = os.environ.get('CLO_FAR15', '0') == '1'
PERT16 = os.environ.get('PERT16', '0') == '1'   # cyc16: uns gap-judgement recovery perturbations (launch while the expert holds / late braking to a stopped lead / late braking to a yield line)   # cyc15: clo seeds restricted to the 'far' variant (dead end -> turnaround -> post-turn stop approach)
KEYS = gen_g.KEYS + ['objs', 'obj_m', 'src', 'man', 'nav', 'sdone'] + (['wps_fix10'] if DUAL10 else []) + (['wps_fix11'] if DUAL11 else []) + (['pert'] if (PERT14 or PERT15 or PERT16) else [])
PKINDS = ['none', 'over', 'fast', 'under', 'lat']


class Pert:
    """cyc14: per stop-sign approach (drive mode, stop zone not yet made) pick one perturbation of the driving policy's action:
    over  = creep plan (1.1-2.2 m, > 0.5 m deadzone -> slow roll ~0.3-0.6 m/s) from d_trig (1-4 m before the line, or as soon as the car is nearly stopped within 4 m) until the front is
            end_u (-0.6..+0.8 m) past the line (violation only past +1.0 m) -> overshot-the-stop-point states;
    fast  = policy plan x1.3-1.8 from 4-12 m before the line until 4 m before it (or 2.5 s) -> too-fast approach;
    under = zero plan (hold) for 1-3 s from 2.5-6 m before the line -> stopped short, must creep up;
    lat   = one lateral jump 0.2-0.5 m + yaw +-0.08 rad at 1-6 m before the line.
    15 % of approaches are left unperturbed. The label is always the (fixed) expert's plan for the state actually visited."""
    def __init__(self, seed):
        self.g = np.random.default_rng(seed + 14_014_000); self.plan = {}; self.on = 0; self.log = []

    def zone(self, w):
        if w.mode != 'drive' or w.turn_pending:
            return None, 0.0
        r = w.route; front = w.ego['s'] + scen.HL
        for z in r.zones:
            if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
                if z.get('stop') and (0, z['key']) not in w.stopped_ok:
                    return z, z['line'] - front
                return None, 0.0
        return None, 0.0

    def act(self, w, a):
        self.on = 0
        z, d = self.zone(w)
        if z is None:
            return a
        key = (id(w.route), z['key']); g = self.g
        if key not in self.plan:
            u = g.random()
            k = 'none' if u < 0.15 else ('over' if u < 0.55 else 'fast' if u < 0.70 else 'under' if u < 0.85 else 'lat')
            p = dict(kind=k, state='wait', li=len(self.log))
            p['d_trig'] = dict(none=-99, over=g.uniform(1.0, 4.0), fast=g.uniform(6, 14), under=g.uniform(2.5, 6), lat=g.uniform(1, 6))[k]
            p.update(L=g.uniform(1.1, 2.2), end_u=g.uniform(-0.6, 0.8), scale=g.uniform(1.3, 1.8), hold=g.uniform(1, 3),
                     off=g.uniform(0.2, 0.5) * g.choice([-1, 1]), dyaw=g.uniform(-0.08, 0.08))
            self.plan[key] = p; self.log.append(dict(kind=k, route=int(w.route.id), t=w.step_i))
        p = self.plan[key]
        if p['state'] == 'wait' and (d < p['d_trig'] or (p['kind'] == 'over' and d < 4.0 and abs(w.ego['v']) < 0.6)):
            p['state'] = 'on'; p['t0'] = w.step_i; self.log[p['li']]['trig_t'] = w.step_i; self.log[p['li']]['trig_d'] = round(float(d), 2)
        if p['state'] != 'on':
            return a
        el = (w.step_i - p['t0']) * sim.DT; k = p['kind']; e = w.ego
        if k == 'over':
            if d < -p['end_u'] or el > 8:
                p['state'] = 'off'; return a
            P = w.route.pos(np.array([e['s'] + p['L'] * (i + 1) / len(a) for i in range(len(a))]))
            self.on = 1; return sim.to_ego(P, e['x'], e['y'], e['yaw'])
        if k == 'fast':
            if d < 4.0 or el > 2.5:
                p['state'] = 'off'; return a
            self.on = 2; return np.asarray(a) * p['scale']
        if k == 'under':
            if el > p['hold']:
                p['state'] = 'off'; return a
            self.on = 3; return np.zeros_like(np.asarray(a))
        if k == 'lat':
            c, s_ = math.cos(e['yaw']), math.sin(e['yaw'])
            e['x'] -= s_ * p['off']; e['y'] += c * p['off']; e['yaw'] = float(e['yaw'] + p['dyaw'])
            p['state'] = 'off'; self.on = 4; return a
        return a

class Pert15:
    """cyc15: perturb ONLY the post-turnaround stop approach (clo: rerouted == 'turn', turn done, drive mode, stop not yet made).
    Per approach a sequence (several perturbations per episode):
      late  (p 0.5): policy plan x1.10-1.35 from d 7-11 m; released as soon as d < max(3.5, v^2/(2*2.0) + 2.0) (a comfortable stop is still possible) or after 2 s;
      over  (p 0.9): creep plan (1.1-2.0 m -> slow roll) from d_trig 0.5-3 m (or once nearly stopped within 4 m) until the front is end_u (-0.5..+0.6 m) past the line
                     (violation only past +1.0 m); released there;
      re-creep (up to 2 more, p 0.6 each): after release, once the car is at rest (|v| < 0.1) and the stop is still not made, creep again to a new end_u
                     (current overshoot + 0.1..0.3 m, capped at +0.7 m).
    No 'fast' approach (cyc14: unrecoverable). Labels = expert (wps_fix11) for every visited state. self.on: 5 late, 6 over, 7 re-creep."""
    def __init__(self, seed):
        self.g = np.random.default_rng(seed + 15_015_000); self.p = None; self.on = 0; self.log = []

    def zone(self, w):
        if w.mode != 'drive' or w.turn_pending or w.rerouted != 'turn':
            return None, 0.0
        r = w.route; front = w.ego['s'] + scen.HL
        for z in r.zones:
            if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
                if z.get('stop') and (0, z['key']) not in w.stopped_ok:
                    return z, z['line'] - front
                return None, 0.0
        return None, 0.0

    def _creep(self, w, a):
        e = w.ego
        P = w.route.pos(np.array([e['s'] + self.p['L'] * (i + 1) / len(a) for i in range(len(a))]))
        return sim.to_ego(P, e['x'], e['y'], e['yaw'])

    def act(self, w, a):
        self.on = 0
        z, d = self.zone(w)
        if z is None:
            return a
        g = self.g; e = w.ego; v = abs(e['v'])
        if self.p is None:
            self.p = p = dict(late=g.random() < 0.5, over=g.random() < 0.9, nrep=int((g.random() < 0.6) + (g.random() < 0.6)), state='late0',
                              d_late=g.uniform(7, 11), scale=g.uniform(1.10, 1.35), d_trig=g.uniform(0.5, 3.0), L=g.uniform(1.1, 2.0), end_u=g.uniform(-0.5, 0.6), rest=0)
            self.log.append(dict(late=p['late'], over=p['over'], nrep=p['nrep'], t=w.step_i, ev=[]))
        p = self.p; L = self.log[-1]
        if p['state'] == 'late0':
            if not p['late']:
                p['state'] = 'over0'
            elif d < p['d_late']:
                p['state'] = 'late'; p['t0'] = w.step_i; L['ev'].append(dict(k='late', t=w.step_i, d=round(float(d), 2), v=round(v, 2)))
        if p['state'] == 'late':
            if d < max(3.5, v * v / 4.0 + 2.0) or (w.step_i - p['t0']) * sim.DT > 2.0:
                p['state'] = 'over0'; L['ev'].append(dict(k='late_off', t=w.step_i, d=round(float(d), 2), v=round(v, 2)))
            else:
                self.on = 5; return np.asarray(a) * p['scale']
        if p['state'] == 'over0':
            if not p['over']:
                p['state'] = 'done'; return a
            if d < p['d_trig'] or (d < 4.0 and v < 0.6):
                p['state'] = 'over'; p['t0'] = w.step_i; L['ev'].append(dict(k='over', t=w.step_i, d=round(float(d), 2), v=round(v, 2)))
            else:
                return a
        if p['state'] in ('over', 'recreep'):
            if d < -p['end_u'] or (w.step_i - p['t0']) * sim.DT > 8:
                L['ev'].append(dict(k=p['state'] + '_off', t=w.step_i, d=round(float(d), 2), v=round(v, 2)))
                p['state'] = 'rest' if p['nrep'] > 0 else 'done'; p['rest'] = 0
                return a
            self.on = 6 if p['state'] == 'over' else 7; return self._creep(w, a)
        if p['state'] == 'rest':
            p['rest'] = p['rest'] + 1 if v < 0.1 else 0
            if p['rest'] >= 3 and -d < 0.6:
                p['nrep'] -= 1; p['end_u'] = min(0.7, -d + g.uniform(0.1, 0.3)); p['L'] = g.uniform(1.1, 1.6)
                p['state'] = 'recreep'; p['t0'] = w.step_i; L['ev'].append(dict(k='recreep', t=w.step_i, d=round(float(d), 2), v=round(v, 2)))
                self.on = 7; return self._creep(w, a)
        return a

class Pert16:
    """cyc16: perturb the ROLLOUT action only, uns family (labels = fixed expert wps_fix11 for every visited state).
    launch (p 0.8 per zone visit): at a stop zone after the full stop is made, or at a yield zone (unprotected left), while the EXPERT holds
        (its plan < 0.5 m) and the ego is slow (< 1 m/s) within [line-2.5, line+0.4]: after a random wait 0-1.5 s push a go plan of
        L 2.5-6 m along the route (premature launch / creep into the box out of turn / into a closing gap). Released as soon as the
        predicted stop point (front + v^2/8) reaches end_pos = min(line + end_u, limit) with limit = commit + 0.3 (all-way, yield: the expert
        still yields only while front <= commit + 0.5) or peek - 0.3 (minor stop: expert's own creep target), or v > v_rel (0.8-2.0 m/s), or 3 s.
        Re-launch (0-2 more, p 0.5 each) once at rest again while the expert still holds and the zone is not passed.
    lead (p 0.5 per encounter, 6 s cooldown): a (nearly) stopped car / obstacle ahead on the path (perceived, v < 1 m/s) at gap 6-28 m and
        ego v > 2.5 m/s: policy plan x1.15-1.40, released once gap - 1.5 <= v^2/(2*3.5) + 1.0 (a 3.5 m/s^2 stop still possible) or after 2.5 s.
    late (p 0.35 per zone): approach to a stop / yield line, plan x1.10-1.35 from d 7-11 m, released once d < max(3.5, v^2/4 + 2) or after 2 s.
    self.on: 8 launch, 9 lead, 10 late; self.post: steps since the last release (for the recovery-window statistics)."""
    def __init__(self, seed):
        self.g = np.random.default_rng(seed + 16_016_000); self.zp = {}; self.on = 0; self.log = []; self.lead = None; self.lead_cool = -999; self.cur = None

    def zone(self, w):
        if w.mode != 'drive' or w.turn_pending:
            return None, 0.0
        r = w.route; front = w.ego['s'] + scen.HL
        for z in r.zones:
            if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
                return z, z['line'] - front
        return None, 0.0

    def _go(self, w, a, L):
        e = w.ego
        P = w.route.pos(np.array([e['s'] + L * (i + 1) / len(a) for i in range(len(a))]))
        return sim.to_ego(P, e['x'], e['y'], e['yaw'])

    def _ev(self, k, w, **kw):
        e = w.ego; self.log.append(dict(k=k, t=w.step_i, s=round(float(e['s']), 2), v=round(float(e['v']), 2), **kw))

    def lead_gap(self, w):
        e = w.ego; obs, _ = w.obstacles_s(w.route, e['s'], max(e['v'], 0.0), 0, rude=True)
        g = [o[0] for o in obs if o[1] < 1.0 and o[2] >= 1.5]   # cars (s0 2.0 / crossing 1.5) and static blocks (1.0) -> cars only
        return min(g) if g else None

    def act(self, w, a, wps):
        self.on = 0
        if w.mode != 'drive' or w.turn_pending:
            return a
        g = self.g; e = w.ego; v = abs(e['v']); front = e['s'] + scen.HL
        plen = float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], wps]), axis=0), axis=1).sum())
        # ---- an active perturbation continues until its release rule fires
        c = self.cur
        if c is not None:
            el = (w.step_i - c['t0']) * sim.DT
            if c['k'] == 'launch':
                stop_pt = front + v * v / 8.0
                if stop_pt >= c['end'] or v > c['vrel'] or el > 3.0:
                    self._ev('launch_off', w, d=round(c['line'] - front, 2), stop_pt_past=round(stop_pt - c['line'], 2)); self.cur = None; return a
                self.on = 8; return self._go(w, a, c['L'])
            if c['k'] == 'lead':
                gp = self.lead_gap(w)
                if gp is None or gp - 1.5 <= v * v / 7.0 + 1.0 or el > 2.5:
                    self._ev('lead_off', w, gap=None if gp is None else round(gp, 2)); self.cur = None; self.lead_cool = w.step_i; return a
                self.on = 9; return np.asarray(a) * c['scale']
            if c['k'] == 'late':
                z, d = self.zone(w)
                if z is None or d < max(3.5, v * v / 4.0 + 2.0) or el > 2.0:
                    self._ev('late_off', w, d=round(d, 2)); self.cur = None; return a
                self.on = 10; return np.asarray(a) * c['scale']
        z, d = self.zone(w)
        if z is not None and (z.get('stop') or z.get('gap') == 'clear' and z.get('prio') == 1):
            key = (id(w.route), z['key'])
            if key not in self.zp:
                fc = bool(z.get('fcfs')); kind = 'allstop' if fc else ('minor' if z.get('stop') else 'left')
                lim = (z['peek'] - 0.3) if 'peek' in z else (z['commit'] + 0.3)
                self.zp[key] = dict(kind=kind, late=g.random() < 0.35, d_late=g.uniform(7, 11), scale=g.uniform(1.10, 1.35), launch=g.random() < 0.8,
                                    nrep=int((g.random() < 0.5) + (g.random() < 0.5)), wait=g.uniform(0.0, 1.5), lim=lim, held=0, done_late=False)
            p = self.zp[key]
            if p['late'] and not p['done_late'] and v > 2.0 and d < p['d_late'] and d > 4.0:
                p['done_late'] = True; self.cur = dict(k='late', t0=w.step_i, scale=p['scale']); self._ev('late', w, zk=p['kind'], d=round(d, 2))
                self.on = 10; return np.asarray(a) * p['scale']
            ready = (not z.get('stop')) or ((0, z['key']) in w.stopped_ok)
            if p['launch'] and ready and plen < 0.5 and v < 1.0 and -0.4 <= d <= 2.5:
                p['held'] += 1
                if p['held'] * sim.DT >= p['wait']:
                    end = min(z['line'] + g.uniform(-0.3, 2.5 if p['kind'] == 'minor' else 0.6), p['lim'])
                    if front + 0.15 < end:
                        p['launch'] = p['nrep'] > 0; p['nrep'] -= 1; p['held'] = 0; p['wait'] = g.uniform(0.3, 1.5)
                        self.cur = dict(k='launch', t0=w.step_i, L=g.uniform(2.5, 6.0), end=end, vrel=g.uniform(0.8, 2.0), line=z['line'])
                        self._ev('launch', w, zk=p['kind'], d=round(d, 2), end_past=round(end - z['line'], 2))
                        self.on = 8; return self._go(w, a, self.cur['L'])
            elif plen >= 0.5:
                p['held'] = 0
        if v > 2.5 and w.step_i - self.lead_cool > 60:
            gp = self.lead_gap(w)
            if gp is not None and 6.0 <= gp <= 28.0 and gp - 1.5 > v * v / 7.0 + 1.0:
                self.lead_cool = w.step_i
                if g.random() < 0.5:
                    self.cur = dict(k='lead', t0=w.step_i, scale=g.uniform(1.15, 1.40)); self._ev('lead', w, gap=round(gp, 2))
                    self.on = 9; return np.asarray(a) * self.cur['scale']
        return a

_net = None


def src_of(seed, map_frac, fams):
    g = np.random.default_rng(seed + 4_242_000)
    return 'map' if g.random() < map_frac else fams[int(g.integers(len(fams)))]


def _lane_idx(lp, e):
    d = np.linalg.norm(lp - np.array([e['x'], e['y']]), axis=-1).min(-1)
    li = np.full(N_LANE, -1, np.int16); o_ = np.argsort(d)[:N_LANE]; li[:len(o_)] = o_
    return li


def sample_map(w, lp):
    s = gen_g.sample(w, lp)
    s['objs'] = np.zeros((scen.MAX_OBJ, 7), np.float32); s['obj_m'] = np.zeros(scen.MAX_OBJ, np.float32)
    s['src'] = np.int8(-1); s['man'] = np.int8(0); s['nav'] = np.zeros(7, np.float32); s['sdone'] = np.float32(0)
    return s


def sample_scen(w, lp):
    s = scen.sample_s(w)
    s['lights'] = np.zeros((A_MAX, 2), np.int8); s['lane_idx'] = _lane_idx(lp, w.ego)
    s['src'] = np.int8(scen.FAMILIES.index(w.mp.fam)); s['man'] = np.int8(w.mode == 'man')
    return s


def run(args):
    """Safety net: an episode that raises (builder / sim bug) is skipped and logged instead of killing the whole run."""
    try:
        return _run(args)
    except Exception as e:
        import traceback
        return dict(error=repr(e)[:300], trace=traceback.format_exc()[-1500:], job=list(map(str, args)))


def _run(args):
    seed, every, level, policy, src = args
    global _net
    sim.DEADZONE = 0.5
    if policy and _net is None:
        import torch
        from model import load_student
        torch.set_num_threads(1); _net = load_student(policy)
    if src == 'map':
        mp = maps.random_map(seed)
        w = maps.GWorld(mp, seed, dart=0.0 if policy else level, pmix=gen_g.PMIX, defensive=True)
        lp, lt, lm = maps.lane_chunks_g(mp); sp, sh, sl = maps.sig_static_g(mp)
        expert, samp, kind = maps.expert_plan_g, sample_map, mp.note
    else:
        mp = scen.BUILDERS[src](seed, held=False)
        w = scen.SWorld(mp, seed, dart=0.0 if policy else level)
        lp, lt, lm = scen.lane_chunks_s(mp)
        sp, sh, sl = np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        expert, samp, kind = scen.expert_plan_s, sample_scen, src
    assert len(lp) <= C_MAX and len(lm) <= R_MAX, (src, len(lp), len(lm))
    out = {k: [] for k in KEYS}
    pert = Pert(seed) if (PERT14 and src != 'map') else (Pert15(seed) if (PERT15 and src == 'clo') else (Pert16(seed) if (PERT16 and src == 'uns') else None)); pon = 0
    while True:
        wps = expert(w)
        if w.step_i % every == 0:
            for k, v in samp(w, lp).items():
                out[k].append(v)
            out['wps'].append(wps.astype(np.float32))
            if PERT14 or PERT15 or PERT16:
                out['pert'].append(np.int8(pon))
            if DUAL10:
                if src != 'map' and w.mode == 'man':
                    old = scen.EXPERT_FIX10; scen.EXPERT_FIX10 = True
                    try:
                        wf = expert(w)
                    finally:
                        scen.EXPERT_FIX10 = old
                else:
                    wf = wps
                out['wps_fix10'].append(wf.astype(np.float32))
            if DUAL11:
                if src != 'map' and w.mode == 'drive':
                    old = scen.EXPERT_FIX11; scen.EXPERT_FIX11 = True
                    try:
                        wf = expert(w)
                    finally:
                        scen.EXPERT_FIX11 = old
                else:
                    wf = wps
                out['wps_fix11'].append(wf.astype(np.float32))
        if policy:
            import student_s
            act = student_s.plan_s(_net, w)
        else:
            act = wps
        if pert is not None:
            act = pert.act(w, act, wps) if isinstance(pert, Pert16) else pert.act(w, act); pon = pert.on
        if w.step(act):
            break
    tab = dict(lane_pts=np.asarray(lp, np.float32), lane_type=lt, route_mask=lm, sig_pos=sp, sig_head=sh, sig_left=sl, kind=kind)
    if len(maps._TOK) > 50:
        maps._TOK.clear()
    near = sorted(getattr(w, 'near', [])); amb = getattr(w, 'ambush', None)
    m = w.metrics()
    if pert is not None:
        m['pert_log'] = pert.log
        m['pert_tags'] = list(getattr(mp, 'tags', []))
        m['pert_events'] = [dict(t=x['t'], type=x['type'], fault=x.get('fault')) for x in w.events if x['type'] in ('collision_car', 'collision_ped', 'collision_obj', 'stop_viol', 'off_route')]
    return {k: np.stack(v) for k, v in out.items()}, tab, m, near, amb


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=3000)
    ap.add_argument('--seed0', type=int, default=1_000_000)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--levels', default='0,0.5,1.0')
    ap.add_argument('--map_frac', type=float, default=0.5, help='share of r4-style procedural-map episodes; rest = scenario families')
    ap.add_argument('--fams', default=','.join(scen.FAMILIES))
    ap.add_argument('--policy', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    t0 = time.time(); lv = [float(x) for x in a.levels.split(',')]; fams = a.fams.split(',')
    if CLO_FAR15:   # cyc15: first E seeds from seed0 whose clo map is the 'far' (dead-end, turnaround) variant; others skipped (logged)
        jobs, s, nskip = [], a.seed0, 0
        while len(jobs) < a.episodes:
            if scen.BUILDERS['clo'](s, held=False).params['variant'] == 'far':
                jobs.append((s, a.every, lv[s % len(lv)], a.policy, 'clo'))
            else:
                nskip += 1
            s += 1
        print(f'CLO_FAR15: {len(jobs)} far seeds {a.seed0}..{s - 1}, {nskip} near skipped', flush=True)
    else:
        jobs = [(s, a.every, lv[s % len(lv)], a.policy, src_of(s, a.map_frac, fams)) for s in range(a.seed0, a.seed0 + a.episodes)]
    E = a.episodes
    D = {k: [] for k in KEYS}; ep, mi = [], []
    M = dict(lane_pts=np.zeros((E, C_MAX, 10, 2), np.float32), lane_type=np.zeros((E, C_MAX), np.int8),
             route_mask=np.zeros((E, R_MAX, C_MAX), np.uint8), sig_pos=np.zeros((E, 2 * A_MAX, 2), np.float32),
             sig_head=np.zeros((E, 2 * A_MAX), np.float32), sig_left=np.zeros((E, 2 * A_MAX), np.float32),
             sig_valid=np.zeros((E, 2 * A_MAX), np.uint8), lane_valid=np.zeros((E, C_MAX), np.uint8))
    by_src, kinds, near, amb, skipped, plog = {}, [], [], [], [], []
    with Pool(a.procs) as p:
        for i, r in enumerate(p.imap(run, jobs, chunksize=2)):
            if isinstance(r, dict):
                skipped.append(r); print('SKIPPED episode', r['job'], r['error'], flush=True); continue
            d, tab, m, nr, ab = r
            for k in KEYS:
                D[k].append(d[k])
            n = len(d['wps']); ep += [jobs[i][0]] * n; mi += [i] * n
            C, R, S = len(tab['lane_pts']), len(tab['route_mask']), len(tab['sig_pos'])
            M['lane_pts'][i, :C] = tab['lane_pts']; M['lane_type'][i, :C] = tab['lane_type']; M['lane_valid'][i, :C] = 1
            M['route_mask'][i, :R, :C] = tab['route_mask']
            if S:
                M['sig_pos'][i, :S] = tab['sig_pos']; M['sig_head'][i, :S] = tab['sig_head']; M['sig_left'][i, :S] = tab['sig_left']; M['sig_valid'][i, :S] = 1
            if 'pert_log' in m:
                plog.append(dict(seed=jobs[i][0], log=m.pop('pert_log'), events=m.pop('pert_events', None), tags=m.pop('pert_tags', None), stop_viol=int(m['stop_viol']), coll_car=int(m['collision_car']), completed=int(m['completed'])))
            by_src.setdefault(jobs[i][4], []).append(m); kinds.append(tab['kind']); near += nr; amb.append(ab)
            if (i + 1) % 250 == 0:
                print(f'{i + 1}/{E} episodes, {time.time() - t0:.0f}s', flush=True)
    out = {k: np.concatenate(v) for k, v in D.items()}
    out['episode'] = np.array(ep, np.int64); out['map'] = np.array(mi, np.int32)
    out.update({'tab_' + k: v for k, v in M.items()})
    np.savez(a.out, **out)
    agg = {s: dict(n=len(ms), **{k: round(float(np.mean([m[k] for m in ms])), 4) for k in ('completed', 'collision_car', 'collision_ped', 'timeout', 'avg_speed')
                                 if all(k in m for m in ms)}) for s, ms in by_src.items()}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_x16', argv=__import__('sys').argv, uns_wide12=scen.UNS_WIDE12, allway13=scen.ALLWAY13, uns_ctrl13=scen.UNS_CTRL13, dual10=DUAL10, dual11=DUAL11, expert_fix11_default=scen.EXPERT_FIX11, stop_back11=scen.STOP_BACK11, expert_fix10_default=scen.EXPERT_FIX10, expert_a10=scen.EXPERT_A10, episodes=E, seed0=a.seed0, samples=int(len(out['wps'])), policy=a.policy,
                levels=lv, map_frac=a.map_frac, fams=fams, pmix=gen_g.PMIX, driver_metrics_by_src=agg,
                samples_by_src={str(k): int((out['src'] == k).sum()) for k in np.unique(out['src'])}, man_samples=int(out['man'].sum()),
                map_kinds={k: kinds.count(k) for k in set(kinds)}, near_violators={k: near.count(k) for k in set(near)},
                ambush={str(k): amb.count(k) for k in set(amb)}, skipped=skipped, pert14=PERT14,
                pert_summary=({k: sum(1 for q in plog for x in q['log'] if x['kind'] == k and ('trig_t' in x or k == 'none')) for k in PKINDS} if PERT14 else None),
                pert_samples=({str(k): int((out['pert'] == k).sum()) for k in range(5)} if PERT14 else None), pert_episodes=plog if (PERT14 or PERT15 or PERT16) else None, pert16=PERT16, pert15=PERT15, clo_far15=CLO_FAR15, seed_list=[j[0] for j in jobs],
                pert15_samples=({str(k): int((out['pert'] == k).sum()) for k in (0, 5, 6, 7)} if PERT15 else None), seconds=round(time.time() - t0, 1))
    json.dump(info, open(a.out.replace('.npz', '_info.json'), 'w'), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str))
