"""d1: SWorld extensions as a SUBCLASS (scen.py / sim.py untouched, so the module can sit on top of e1's fixed code).

DWorld(mp, seed, dart=0, pmix=None, dis=None, jitter=None)
  pmix   NPC driver personalities {name: prob}; names: normal, aggr, hes, roll  (scen's own 'rude' draw is kept as is).
         aggr  desired speed x1.2, IDM headway T 0.7 s, b 4.5 (brakes late and hard), s0 x0.5, gap need x0.55 - 0.5 s, full stop 0.5 s
         hes   desired speed x0.8, T 2.0 s, b 2.0, gap need x1.6 + 1.0 s, full stop 2.5 s
         roll  occasional rule breaker: a stop sign counts as 'made' once it is below 2.5 m/s within [line-3, line+1] (rolling stop);
               it still yields to cars by the normal gap rules
         Personality draws use a SEPARATE rng -> pmix=None gives exactly scen.SWorld.
  dis    driving-irrelevant distractors {'park': n, 'cone': n, 'leave': n, 'walk': n, 'seed': k}: parked cars / cones OFF the road
         (>= 5.5 m from every lane path point, no overlap with statics, never occluding: occl=False), cars placed on a path AFTER all of
         its conflicts with the ego route, driving away, pedestrians walking ALONG sidewalks (kept >= 3.8 m from every lane path).
         Everything carries dis=True. No draw from the world rng -> the base world stream is unchanged.
         The caller must still verify that the EXPERT is unchanged (verify_expert in d1dis.py); if not, it is not a distractor.
  jitter mining variants {'seed': k, 'ds': m, 'dv': frac, 'dens': frac}: after warm-up every NPC car is moved along its path by
         U(-ds, ds) (no overlap), speed x U(1-dv, 1+dv), desired speed x U(0.9, 1.1); traffic density x U(1-dens, 1+dens).
make_world(fam, seed, held=False, ctrl='', **kw): builder dispatch incl. 'uny' (training-range unsignalized Y / 5-way, scen_y5).
"""
import math
import numpy as np
import scen
from scen import HL, HW, CAR_L, CAR_W, DT, wrap

PERS = dict(normal=dict(vd=1.0, T=None, b=None, s0=1.0, gap=1.0, gap_add=0.0, hold=1.0, roll=False),
            aggr=dict(vd=1.2, T=0.7, b=4.5, s0=0.5, gap=0.55, gap_add=-0.5, hold=0.5, roll=False),
            hes=dict(vd=0.8, T=2.0, b=2.0, s0=1.3, gap=1.6, gap_add=1.0, hold=2.5, roll=False),
            roll=dict(vd=1.0, T=None, b=None, s0=1.0, gap=1.0, gap_add=0.0, hold=1.0, roll=True))
PMIX_TRAIN = dict(normal=0.55, aggr=0.18, hes=0.17, roll=0.10)
PMIX_EVAL = dict(normal=0.45, aggr=0.20, hes=0.20, roll=0.15)

_CUR = dict(on=False, p=None)
_idm0 = scen.idm


def _idm_pers(v, v0, obs, amax=2.0, b=3.0, T=1.2):
    p = _CUR['p'] if _CUR['on'] else None
    if p is None:
        return _idm0(v, v0, obs, amax=amax, b=b, T=T)
    if p['s0'] != 1.0:
        obs = [(g, vo, z * p['s0']) for g, vo, z in obs]
    return _idm0(v, v0, obs, amax=amax, b=p['b'] or b, T=p['T'] or T)


scen.idm = _idm_pers   # module global used by SWorld._step_world / expert_plan_s; identical unless a DWorld NPC step is running


def make_map(fam, seed, held=False, ctrl=''):
    old = scen.UNS_CTRL13
    try:
        scen.UNS_CTRL13 = ctrl
        if fam == 'uny':
            import scen_y5
            return scen_y5.build_uny(seed, held=held)
        return scen.BUILDERS[fam](seed, held=held)
    finally:
        scen.UNS_CTRL13 = old


def make_world(fam, seed, held=False, ctrl='', **kw):
    return DWorld(make_map(fam, seed, held, ctrl), seed, **kw)


class DWorld(scen.SWorld):
    def __init__(self, mp, seed, dart=0.0, pmix=None, dis=None, jitter=None):
        self.pmix = pmix; self.prng = np.random.default_rng(int(seed) * 13 + 7_777)
        self.dis_cfg = dis; self.jit = jitter; self._blk_me = None
        if jitter:
            self.jrng = np.random.default_rng(int(seed) * 31 + 1000 * int(jitter.get('seed', 0)) + 555)
            mp.density = tuple(x * float(self.jrng.uniform(1 - jitter.get('dens', 0.1), 1 + jitter.get('dens', 0.1))) for x in mp.density)
        super().__init__(mp, seed, dart=dart)
        if jitter:
            self._jitter_cars()
        self.n_dis = dict(park=0, cone=0, leave=0, walk=0)
        if dis:
            self.drng = np.random.default_rng(int(seed) * 17 + 1009 * int(dis.get('seed', 0)) + 3)
            self._add_distractors(dis)
            self.perceive()

    # ------------------------------------------------------------------ personalities
    def _spawn(self, sp, s, v, u=None):
        c = super()._spawn(sp, s, v, u)
        if self.pmix and c['pers'] != 'rude':
            names = list(self.pmix); pr = np.array([self.pmix[k] for k in names], float)
            k = names[int(np.searchsorted(np.cumsum(pr / pr.sum()), self.prng.uniform()))]
            c['pers'] = k; c['vd'] *= PERS[k]['vd']
        return c

    def _pers(self, cid):
        if cid == 0 or not self.pmix:
            return None
        for c in self.cars:
            if c['id'] == cid:
                return PERS.get(c['pers'])
        return None

    def obstacles_s(self, r, s, v, me_id, rude=False):
        if _CUR['on']:
            _CUR['p'] = self._pers(me_id)
        return super().obstacles_s(r, s, v, me_id, rude=rude)

    def _step_world(self):
        if not self.pmix:
            return super()._step_world()
        _CUR['on'] = True
        try:
            return super()._step_world()
        finally:
            _CUR['on'] = False; _CUR['p'] = None

    def _blocked(self, r, s, v, me_id, z):
        self._blk_me = me_id
        try:
            return super()._blocked(r, s, v, me_id, z)
        finally:
            self._blk_me = None

    def _t_need(self, s, v, dist, vmax=6.0, a=2.0):
        t = super()._t_need(s, v, dist, vmax=vmax, a=a)
        p = self._pers(self._blk_me) if self._blk_me else None
        if p is None:
            return t
        return max(0.0, t * p['gap'] + p['gap_add'])

    def _zone_book(self):
        super()._zone_book()
        if not self.pmix:
            return
        pc = {c['id']: PERS.get(c['pers']) for c in self.cars}
        for c in self.cars:
            p = pc.get(c['id'])
            if p is None:
                continue
            front = c['s'] + HL
            for z in c['r'].zones:
                if front > z['commit'] + 0.5 or c['s'] > z['s1']:
                    continue
                k = (c['id'], z['key'])
                if z.get('stop'):
                    if p['roll'] and z['line'] - 3.0 <= front <= z['line'] + 1.0 and c['v'] < 2.5:
                        if k not in self.stopped_ok and c.get('viol_t') is None and not (k in self.stop_t and self.t - self.stop_t[k] >= 1.0 - 1e-6):
                            c['viol_t'] = self.t   # rolling stop = rule violation (e1 scorer: EXPERT_FIX_E1_VIOL treats such a car like a red-runner)
                        self.stopped_ok.add(k)
                        if self.t_arr.get(c['id'], (None,))[0] != z['key']:
                            self.t_arr[c['id']] = (z['key'], self.t)
                    elif k in self.stop_t and not p['roll']:
                        el = self.t - self.stop_t[k]
                        if el >= p['hold'] - 1e-6:
                            self.stopped_ok.add(k)
                        elif k in self.stopped_ok:
                            self.stopped_ok.discard(k)
                break

    # ------------------------------------------------------------------ mining variants
    def _jitter_cars(self):
        g = self.jrng; ds = float(self.jit.get('ds', 3.0)); dv = float(self.jit.get('dv', 0.15))
        for c in self.cars:
            for _ in range(5):
                s_new = float(np.clip(c['s'] + g.uniform(-ds, ds), 0.0, c['r'].length - 2.0))
                p = c['r'].pos(s_new)
                if all(np.linalg.norm(q['p'] - p) > CAR_L + 1.0 for q in self.cars if q is not c) and \
                        math.hypot(p[0] - self.ego['x'], p[1] - self.ego['y']) > 8.0:
                    c['s'] = s_new; c['p'] = p; c['yaw'] = float(c['r'].heading(s_new)); break
            c['v'] = max(0.0, c['v'] * float(g.uniform(1 - dv, 1 + dv))); c['vd'] *= float(g.uniform(0.9, 1.1))
        self.trk_c = {}; self.perceive()

    # ------------------------------------------------------------------ distractors
    def _path_tree(self):
        if not hasattr(self.mp, '_d1_tree'):
            from scipy.spatial import cKDTree
            P = np.concatenate([p.pts for p in self.mp.paths])
            self.mp._d1_tree = cKDTree(P)
        return self.mp._d1_tree

    def _free_spot(self, p, half):
        for o in self.statics:
            if np.min(scen.rect_dist(np.asarray(p)[None], o['p'][0], o['p'][1], o['yaw'], o['L'] / 2, o['W'] / 2)) < half + 1.0:
                return False
        return True

    def _add_distractors(self, cfg):
        g = self.drng; T = self._path_tree(); paths = [p for p in self.mp.paths if getattr(p, 'lane', None) is not None] or self.mp.paths
        e = self.ego; ego_xy = np.array([e['x'], e['y']])
        placed = []

        def cand(dmin, dmax):
            P = paths[int(g.integers(len(paths)))]; s = float(g.uniform(0, P.length)); h = float(P.heading(s))
            side = 1.0 if g.uniform() < 0.5 else -1.0; d = float(g.uniform(dmin, dmax))
            q = P.pos(s) + side * d * np.array([-math.sin(h), math.cos(h)])
            return q, h

        for kind, n, dmin, L, W in (('park', cfg.get('park', 0), 5.5, CAR_L, CAR_W), ('cone', cfg.get('cone', 0), 5.0, 0.5, 0.5)):
            for _ in range(int(n)):
                for _try in range(40):
                    q, h = cand(dmin, dmin + 3.0)
                    if T.query(q)[0] < dmin - 0.05 or np.linalg.norm(q - ego_xy) < 10 or any(np.linalg.norm(q - x) < 6 for x in placed):
                        continue
                    if not self._free_spot(q, max(L, W) / 2):
                        continue
                    self.statics.append(scen.S('car' if kind == 'park' else 'cone', q, h, L=L, W=W, block=True, occl=False, dis=True))
                    placed.append(q); self.n_dis[kind] += 1; break
        for _ in range(int(cfg.get('walk', 0))):
            for _try in range(40):
                q, h = cand(4.2, 6.0)
                if T.query(q)[0] < 3.9 or np.linalg.norm(q - ego_xy) < 8:
                    continue
                sg = 1.0 if g.uniform() < 0.5 else -1.0; spd = float(g.uniform(1.0, 1.5)); u = sg * np.array([math.cos(h), math.sin(h)])
                left = 0.0
                while left < 40.0 and T.query(q + u * (left + 0.5))[0] >= 3.8:
                    left += 0.5
                if left < 6.0:
                    continue
                self.peds.append(dict(id=200000 + self.n_dis['walk'], p=np.asarray(q, float), vel=u * spd, left=left, dash=False, amb=False, dis=True))
                self.n_dis['walk'] += 1; break
        er = self.route
        for _ in range(int(cfg.get('leave', 0))):
            for _try in range(40):
                P = self.mp.paths[int(g.integers(len(self.mp.paths)))]
                if P is er or P.id == er.id:
                    continue
                ks = self.mp.conf(er, P)
                if any(k['kind'] == 'merge' for k in ks):
                    continue
                b1 = max([k['b1'] for k in ks] + [z['s1'] for z in P.zones] + [0.0])
                s0 = b1 + 8.0 + float(g.uniform(0, 10))
                if s0 > P.length - 25:
                    continue
                p = P.pos(s0); hh = float(P.heading(s0))
                if np.linalg.norm(p - ego_xy) < 15 or any(np.linalg.norm(c['p'] - p) < 15 for c in self.cars):
                    continue
                if (p - ego_xy) @ np.array([math.cos(hh), math.sin(hh)]) <= 0:   # must drive AWAY from the ego
                    continue
                rest = P.pts[int(s0 / scen.RES):]
                if not hasattr(self, '_rt_tree') or self._rt_id != id(er):
                    from scipy.spatial import cKDTree
                    self._rt_tree = cKDTree(er.pts); self._rt_id = id(er)
                if len(rest) == 0 or float(self._rt_tree.query(rest)[0].min()) < 6.0:   # its remaining path never comes near the ego route
                    continue
                c = dict(id=100000 + self.n_dis['leave'], r=P, s=s0, v=float(g.uniform(6, 9)), vd=10.5, p=p, yaw=float(P.heading(s0)), pers='normal',
                         L=CAR_L, W=CAR_W, viol_t=None, dis=True)
                self.cars.append(c); self.n_dis['leave'] += 1; break

    # ------------------------------------------------------------------ helpers
    def hide_distractors(self):
        """Context helper for input-sensitivity: returns a restore() after removing distractor entries from the ego's perceived lists."""
        pc, pp, po = self.perc_cars, self.perc_peds, self.perc_obj
        dc = {c['id'] for c in self.cars if c.get('dis')}; dp = {p['id'] for p in self.peds if p.get('dis')}
        self.perc_cars = [c for c in pc if c['id'] not in dc]; self.perc_peds = [p for p in pp if p['id'] not in dp]
        self.perc_obj = {i for i in po if not self.statics[i].get('dis')}

        def restore():
            self.perc_cars, self.perc_peds, self.perc_obj = pc, pp, po
        return restore


def car_ids(w, car_r=90.0, max_cars=24):
    """ids of the perceived cars in the exact slot order of sim.observe(perceived=True, car_r=90, max_cars=24) (sample_s)."""
    src = w.perc_cars
    if not src:
        return np.full(max_cars, -1, np.int64)
    xy = np.array([w.ego['x'], w.ego['y']]); C = np.array([[c['p'][0], c['p'][1]] for c in src])
    d = np.linalg.norm(C - xy, axis=1); o = [i for i in np.argsort(d) if d[i] < car_r][:max_cars]
    out = np.full(max_cars, -1, np.int64); out[:len(o)] = [src[i]['id'] for i in o]
    return out


# ---------------------------------------------------------------------- d1 learnability inputs (decisions.md amendment M1)
EXT_CAR = 5   # per car: blinker one-hot (left / straight / right = its route's turn at its next junction), arrived-at-line bit, seconds since arrival / 10 (cap 1)
EXT_EGO = 2   # ego: arrived-at-line bit, seconds since its own arrival / 10 (cap 1)


def _cur_zone(r, s):
    for z in getattr(r, 'zones', None) or []:
        if s + HL <= z['commit'] + 0.5 and s <= z['s1']:
            return z
    return None


def _arr(w, cid, r, s):
    ta = getattr(w, 't_arr', {}).get(cid)
    if not ta or ta[1] is None or r is None:
        return 0.0, 0.0
    z = _cur_zone(r, s)
    if z is None or ta[0] != z['key']:
        return 0.0, 0.0
    return 1.0, min(1.0, max(0.0, (w.t - ta[1]) / 10.0))


def _blink(r, s):
    if r is None:
        return 1
    if hasattr(r, 'next_crossing'):
        try:
            x = r.next_crossing(s)
            return int(np.clip(x['turn'], 0, 2)) if x else 1
        except Exception:
            return 1
    return int(np.clip(getattr(r, 'turn', 1), 0, 2))


def ext_feats(w, ids):
    """(K,5) car extras in the slot order `ids` (car_ids / car_ids_map) + (2,) ego extras. Blinker/arrival come from the car's true
    state (a real driver sees the blinker and remembers who stopped first)."""
    by = {c['id']: c for c in w.cars}
    out = np.zeros((len(ids), EXT_CAR), np.float32)
    for j, cid in enumerate(ids):
        if cid < 0:
            continue
        c = by.get(int(cid))
        if c is None:
            out[j, 1] = 1.0; continue
        out[j, _blink(c.get('r'), c['s'])] = 1.0
        out[j, 3], out[j, 4] = _arr(w, c['id'], c.get('r'), c['s'])
    e = w.ego; ego = np.zeros(EXT_EGO, np.float32)
    if getattr(w, 'mode', 'drive') == 'drive':
        ego[0], ego[1] = _arr(w, 0, w.route, e['s'])
    return out, ego
