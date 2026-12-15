"""Held-out road layouts for the generalisation test (never used for training).
Generic junction geometry: any number of junctions, approaches (arms) at arbitrary angles, optional curved arms,
per-arm lane width / left-pocket length, roads linking two junctions, independent signal offsets per junction.
Same rules as sim.py: right-hand traffic, lagging protected left arrow, pedestrians, jaywalkers, ego perception
(range + occlusion + 1 s memory), shared controller (incl. dead zone). The standard map stays in sim.py unchanged.
"""
import math
import numpy as np
import sim
from sim import DT, CAR_L, RES, V_CRUISE, GREEN, YELLOW, RED, CYCLE, wrap, idm, car_circles, light_state, axis_phase


class Approach:
    """One arm of a junction. Centerline runs outward from the junction center; d = distance along it."""

    def __init__(self, idx, j, center, H, phi, length, group, lo=3.5, pocket=40.0, taper=12.0, curve=None, entry=True):
        self.idx, self.j, self.H, self.phi, self.length, self.group = idx, j, H, phi, length, group
        self.lo, self.pocket, self.taper, self.road_half = lo, pocket, taper, 1.5 * lo
        self.entry, self.partner, self.curve = entry, None, curve
        n = int(round(length / 0.25)) + 1
        d = np.linspace(0, length, n); hd = np.full(n, float(phi))
        if curve:   # straight for d0, then an arc of radius R turning by ang (rad, + = ccw going outward)
            d0, R, ang = curve
            m = d > d0
            hd[m] = phi + np.sign(ang) * np.minimum(d[m] - d0, abs(ang) * R) / R
        xy = np.zeros((n, 2)); step = d[1] - d[0]
        xy[1:] = np.cumsum(np.stack([np.cos(hd[:-1]), np.sin(hd[:-1])], 1) * step, 0)
        self.d, self.hd, self.xy = d, hd, xy + np.asarray(center, float)

    def cl(self, d):
        return np.array([np.interp(d, self.d, self.xy[:, 0]), np.interp(d, self.d, self.xy[:, 1])])

    def tan(self, d):
        h = float(np.interp(d, self.d, self.hd)); return np.array([math.cos(h), math.sin(h)])

    def lane(self, d, o, inbound=True):
        t = self.tan(d); r = np.array([-t[1], t[0]]) if inbound else np.array([t[1], -t[0]])
        return self.cl(d) + o * r

    def off(self, d, left):
        if not left or d > self.H + self.pocket + self.taper:
            return self.lo
        if d < self.H + self.pocket:
            return 0.0
        f = (d - self.H - self.pocket) / self.taper
        return self.lo * (0.5 - 0.5 * math.cos(math.pi * f))


def classify(ai, ao):
    rel = wrap(ao.phi - (ai.phi + math.pi))     # outbound heading relative to inbound travel heading
    return 0 if rel > 0.6 else (2 if rel < -0.6 else 1)


class GRoute(sim.Route):
    def __init__(self, mp, chain, rid, offfn=None):
        self.id, self.chain = rid, chain
        raw, marks = [], []
        self.merge_s = 1e9
        for k, (ai, ao) in enumerate(chain):
            J = mp.J[ai.j]; H = J['H']; turn = classify(ai, ao); left = turn == 0
            d_start = ai.length if k == 0 else ai.length - mp.J[chain[k - 1][1].j]['H']
            of = (lambda dd, ai=ai, left=left: offfn(ai, dd)) if (offfn is not None and k == 0) else (lambda dd, ai=ai, left=left: ai.off(dd, left))
            raw += [ai.lane(dd, of(dd), True) for dd in np.arange(d_start, H, -0.5)]
            p_in = ai.lane(H, of(H), True); u = -ai.tan(H)
            p_out = ao.lane(H, ao.lo, False); v = ao.tan(H)
            i_in = len(raw)
            if turn == 1 and abs(u[0] * v[1] - u[1] * v[0]) < 0.05:
                conn = [p_in + (p_out - p_in) * q for q in np.linspace(0, 1, 30)]
            else:
                A = np.array([[u[0], v[0]], [u[1], v[1]]]); ab = np.linalg.solve(A, p_out - p_in)
                h1, h2 = 0.55 * abs(ab[0]), 0.55 * abs(ab[1])
                c1 = p_in + h1 * u; c2 = p_out - h2 * v
                conn = [(1 - q) ** 3 * p_in + 3 * (1 - q) ** 2 * q * c1 + 3 * (1 - q) * q ** 2 * c2 + q ** 3 * p_out
                        for q in np.linspace(0, 1, 80)]
            raw += conn[:-1]; i_out = len(raw)
            marks.append(dict(j=ai.j, ain=ai.idx, aout=ao.idx, turn=turn, i_in=i_in, i_out=i_out, conn=np.array(conn)))
        ao = chain[-1][1]
        raw += [ao.lane(dd, ao.lo, False) for dd in np.arange(mp.J[ao.j]['H'], ao.length + 0.01, 1.0)]
        raw = np.array(raw)
        seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        cum_all = np.concatenate([[0], np.cumsum(seg)])
        keep = np.concatenate([[True], seg > 1e-6]); rawk = raw[keep]; cum = cum_all[keep]
        self.length = cum[-1]
        ss = np.arange(0, self.length, RES)
        self.pts = np.stack([np.interp(ss, cum, rawk[:, 0]), np.interp(ss, cum, rawk[:, 1])], 1)
        dd_ = np.gradient(self.pts, axis=0)
        self.head = np.arctan2(dd_[:, 1], dd_[:, 0]); self.n = len(ss)
        self.crossings = []
        for m in marks:
            J = mp.J[m['j']]; H = J['H']
            b0, b1 = float(cum_all[m['i_in']]), float(cum_all[m['i_out']])
            opp = [a.idx for a in J['apps'] if a.idx != m['ain'] and abs(wrap(a.phi - mp.A[m['ain']].phi - math.pi)) < 0.6]
            self.crossings.append(dict(j=m['j'], ain=m['ain'], aout=m['aout'], turn=m['turn'], s_box0=b0, s_box1=b1,
                                       s_stop=b0 - (J['stop_d'] - H), s_cw_in=b0 - (J['cw_c'] - H), s_cw_out=b1 + (J['cw_c'] - H),
                                       opp=opp[0] if opp else None, conn=m['conn']))
        x0, xl = self.crossings[0], self.crossings[-1]
        self.s_stop, self.s_cw_in, self.s_box0 = x0['s_stop'], x0['s_cw_in'], x0['s_box0']
        self.s_box1, self.s_cw_out = xl['s_box1'], xl['s_cw_out']
        self.s_goal = xl['s_box1'] + 30.0
        self.a, self.turn, self.exit_leg = chain[0][0].idx, x0['turn'], chain[-1][1].idx
        self.turns = tuple(x['turn'] for x in self.crossings)
        self.conn_pts = x0['conn']
        dh = np.abs(wrap(np.diff(self.head, append=self.head[-1]))) / RES
        k = np.convolve(dh, np.ones(9) / 9, mode='same')
        vlim = np.minimum(V_CRUISE, np.sqrt(2.2 / np.maximum(k, 1e-4)))
        v0 = vlim.copy()
        for i in range(self.n - 2, -1, -1):
            v0[i] = min(v0[i], math.sqrt(v0[i + 1] ** 2 + 2 * 1.5 * RES))
        self.v0 = v0
        if offfn is not None:   # arc length where the late lane change starts (entry is ~straight near the box)
            self.merge_s = self.crossings[0]['s_box0'] - (offfn.d_start + 6.0 - mp.J[chain[0][0].j]['H'])

    def next_crossing(self, s):
        """Crossing whose stop line / box is next (or current) for a car whose center is at s."""
        for x in self.crossings:
            if s < x['s_box1'] + 5.0:
                return x
        return self.crossings[-1]


class GMap:
    def __init__(self, name, label, junctions, links=(), max_steps=600, warmup=40, ego_filter=None, note=''):
        """junctions: list of dict(c, H, apps=[dict(phi, length, group, lo, pocket, taper, curve, key)]).
        links: pairs of app keys that are the two ends of one road between junctions."""
        self.name, self.label, self.max_steps, self.warmup, self.note = name, label, max_steps, warmup, note
        self.J, self.A, keys = [], [], {}
        for jdx, js in enumerate(junctions):
            H = js['H']
            J = dict(idx=jdx, c=np.asarray(js['c'], float), H=H, stop_d=H + 5.5, cw_c=H + 2.5, R=H * 1.25, apps=[])
            for asp in js['apps']:
                ap = Approach(len(self.A), jdx, J['c'], H, asp['phi'], asp.get('length', 80.0), asp['group'],
                              lo=asp.get('lo', 3.5), pocket=asp.get('pocket', 40.0), taper=asp.get('taper', 12.0),
                              curve=asp.get('curve'))
                self.A.append(ap); J['apps'].append(ap); keys[asp.get('key', (jdx, len(J['apps']) - 1))] = ap
            self.J.append(J)
        for ka, kb in links:
            a, b = keys[ka], keys[kb]; a.partner, b.partner = b, a; a.entry = b.entry = False
        self.entries = [a for a in self.A if a.entry]
        self.routes = []
        for e in self.entries:
            for ch in self._paths(e):
                self.routes.append(GRoute(self, ch, len(self.routes)))
        self.by_chain = {tuple((ai.idx, ao.idx) for ai, ao in r.chain): r for r in self.routes}
        self.ego_routes = [r for r in self.routes if (ego_filter is None or ego_filter(r))]

    def _paths(self, ai):
        out = []
        for ao in self.J[ai.j]['apps']:
            if ao is ai:
                continue
            if ao.partner is not None:
                out += [[(ai, ao)] + rest for rest in self._paths(ao.partner)]
            else:
                out.append([(ai, ao)])
        return out

    def npc_route(self, e, tu):
        """Deterministic route choice from one uniform draw: left 20 %, straight 55 %, right 25 % at every junction."""
        ai, chain, u, k = e, [], tu, 0
        while True:
            opts = {classify(ai, ao): ao for ao in self.J[ai.j]['apps'] if ao is not ai}
            want = 0 if u < 0.2 else (1 if u < 0.75 else 2)
            ao = opts.get(want) or opts.get(1) or opts.get(2) or opts.get(0)
            chain.append((ai.idx, ao.idx))
            if ao.partner is None:
                return self.by_chain[tuple(chain)]
            ai = ao.partner; k += 1; u = (tu * 7.31 ** k) % 1.0

    def cut_route(self, e, tu):
        """Late lane change on the approach (NPC only): tu < 0.5 -> from the through lane into the left pocket
        ~18-24 m before the box (upstream of the stop-line queue) ('in'); else from the pocket back into the through lane and straight on ('out')."""
        kind = 'in' if tu < 0.5 else 'out'
        key = (e.idx, kind)
        if not hasattr(self, '_cut'):
            self._cut = {}
        if key not in self._cut:
            opts = {classify(e, ao): ao for ao in self.J[e.j]['apps'] if ao is not e}
            ao = opts.get(0 if kind == 'in' else 1)
            if ao is None or e.pocket < 18:
                self._cut[key] = None
            else:
                H = self.J[e.j]['H']; ds = H + 18.0

                def offfn(a, d, kind=kind, ds=ds):
                    f = min(1.0, max(0.0, (d - ds) / 6.0)); f = 0.5 - 0.5 * math.cos(math.pi * f)   # 1 far, 0 near
                    if kind == 'in':
                        return a.lo * f
                    return a.off(d, True) * f + a.lo * (1 - f)
                offfn.d_start = ds
                chain = [(e, ao)]
                while ao.partner is not None:
                    nxt = {classify(ao.partner, b): b for b in self.J[ao.partner.j]['apps'] if b is not ao.partner}
                    b = nxt.get(1) or list(nxt.values())[0]; chain.append((ao.partner, b)); ao = b
                self._cut[key] = GRoute(self, chain, -1, offfn=offfn)
        return self._cut[key]

    def in_box(self, p, m=0.5):
        return any(math.hypot(p[0] - J['c'][0], p[1] - J['c'][1]) < J['R'] + m for J in self.J)


PERS_CAR = ['normal', 'aggr', 'redrun', 'cutin', 'distr']
PERS_PED = ['normal', 'slow', 'dash']
PERS_KO = dict(aggr='난폭', redrun='신호위반차', cutin='끼어들기', distr='급정거', slow='느린 보행자', dash='무단횡단')
PMIX_TRAIN = dict(car=[0.70, 0.10, 0.07, 0.06, 0.07], ped=[0.75, 0.15, 0.10], ambush=0.5)
PMIX_TEST = dict(car=[0.45, 0.15, 0.15, 0.10, 0.15], ped=[0.50, 0.20, 0.30], ambush=0.9)
AMBUSH = ['redrun', 'cutin', 'distr', 'dash']


_E = __import__('os').environ.get
# ---- e1 (2026-12-13) flags, default OFF (= r2 / EVAL-R1 behaviour). See drive_sim_e1/diag/e1_diag.md.
EXPERT_FIX_E1_GYIELD = _E('EXPERT_FIX_E1_GYIELD', '0') == '1'   # rule (expert+NPC): yield to conflicting same-green movements of NON-opposite approaches
EXPERT_FIX_E1_UNJAM = _E('EXPERT_FIX_E1_UNJAM', '0') == '1'     # sim (NPC): an NPC standing >= UNJAM_S ignores stopped crossing NPCs (gridlock)
EXPERT_FIX_E1_PEDPASS = _E('EXPERT_FIX_E1_PEDPASS', '0') == '1'  # sim: a standing ego is not 'hit' by a walking pedestrian
EXPERT_FIX_E1_BUDGET = _E('EXPERT_FIX_E1_BUDGET', '0') == '1'   # scorer: episode budget >= 120 s (approach + 2 signal cycles + exit)
UNJAM_S = 6.0
RANK = {1: 2, 2: 1, 0: 0}   # straight > right > left


class GWorld(sim.World):
    """pmix=None and defensive=False reproduce the baseline held-out worlds exactly (personality draws use a separate rng)."""

    def __init__(self, mp, seed, dart=0.0, pmix=None, defensive=False):
        rng = np.random.default_rng(seed)
        self.mp, self.rng, self.seed, self.dart = mp, rng, seed, dart
        self.pmix, self.defensive = pmix, defensive
        self.prng = np.random.default_rng(seed + 99991)
        self.t = 0.0; self.step_i = 0
        self.offsets = [float(rng.uniform(0, CYCLE)) for _ in mp.J]; self.offset = self.offsets[0]
        self.density = rng.uniform(0.03, 0.09)
        self.ped_rate = rng.uniform(0.02, 0.10)
        self.route = mp.ego_routes[int(rng.integers(len(mp.ego_routes)))]
        s0 = rng.uniform(15, 45); v0 = rng.uniform(3, 9)
        self.jay = None
        if rng.uniform() < 0.45:
            leg_choice = rng.uniform() < 0.6
            self.jay = dict(entry=bool(leg_choice), trig=rng.uniform(16, 32), speed=rng.uniform(1.1, 1.6), done=False)
        self.ambush = None; self.amb_done = False
        if pmix:
            u = self.prng.uniform(size=4)
            if u[0] < pmix['ambush']:
                self.ambush = AMBUSH[int(u[1] * len(AMBUSH))]
            if self.ambush == 'dash':
                self.jay = dict(entry=bool(u[2] < 0.6), trig=10 + 6 * u[3], speed=2.6 + 0.6 * u[2], done=False, dash=True)
        self.cars = []; self.next_id = 1; self.peds = []; self.next_pid = 0; self._byid = {}; self._still = {}
        self._pend = None
        for e in mp.entries:
            s = rng.uniform(0, 15); lim = mp.npc_route(e, 0.5).crossings[0]['s_box0'] - 3
            while s < lim:
                self._pend = self._draw_pers() if pmix else None
                self._add_car(e, s, rng.uniform(5, 9))
                s += rng.uniform(14, 40)
        self._pend = None
        self.ego = None
        for _ in range(mp.warmup):
            self._step_world()
        p = self.route.pos(s0); h0 = float(self.route.heading(s0))
        self.cars = [c for c in self.cars if not (np.linalg.norm(c['p'] - p) < 14 and abs(wrap(c['yaw'] - h0)) < 0.5)
                     and np.linalg.norm(c['p'] - p) > 4]
        self._byid = {c['id']: c for c in self.cars}
        self.ego = dict(x=p[0], y=p[1], yaw=h0, v=v0, steer=0.0, s=s0)
        self.ego_s_start = s0
        self.dart_steer = 0.0
        self.ev = dict(collision_car=0, collision_ped=0, red=0, off_route=0, completed=0, coll_fault=0, coll_unavoid=0)
        self.events = []; self.done = False; self.speed_sum = 0.0; self.saw_red = False
        self.min_ped_dist = 99.0; self.hist = []; self.first_seen = {}; self.near = set()
        self.trk_c, self.trk_p = {}, {}
        self.perceive()

    # ---------- personalities ----------
    def _draw_pers(self):
        return PERS_CAR[int(np.searchsorted(np.cumsum(self.pmix['car']), self.prng.uniform()))]

    def _add_car(self, e, s, v, tu=None, vd=None, pers=None, route=None):
        if tu is None:
            tu, vd = self.rng.uniform(), self.rng.uniform(8, 11)
        pers = pers or self._pend or 'normal'
        r = route or self.mp.npc_route(e, tu)
        car = dict(id=self.next_id, r=r, s=s, v=v, vd=vd, p=r.pos(s), yaw=float(r.heading(s)), pers=pers, viol_t=None)
        if pers == 'aggr':
            car['vd'] = vd + 2.5
        if pers == 'cutin' and route is None:
            cr = self.mp.cut_route(e, tu)
            if cr is None:
                car['pers'] = 'normal'
            else:
                car['r'] = cr; car['p'] = cr.pos(s); car['yaw'] = float(cr.heading(s))
        if car['pers'] == 'distr':
            car['ohist'] = []; car['brake_until'] = -1.0
        self.cars.append(car); self._byid[car['id']] = car
        self.next_id += 1
        return car

    def lights(self):
        return [light_state(a.group, self.t, self.offsets[a.j]) for a in self.mp.A]

    @staticmethod
    def xcolor(x, lights):
        return lights[x['ain']][1 if x['turn'] == 0 else 0]

    def _young_red(self, x, sec=4.0):
        a = self.mp.A[x['ain']]
        old = light_state(a.group, self.t - sec, self.offsets[a.j])[1 if x['turn'] == 0 else 0]
        return old != RED

    def obstacles(self, r, s, v, me_id, lights):
        obs = []
        ss = s + np.arange(0, 40.01, 1.0)
        P = r.pos(ss); T = r.heading(ss)
        ents = self.entities(me_id); ib = self.mp.in_box
        me = self._byid.get(me_id) if me_id > 0 else None
        pers = me['pers'] if me else 'normal'
        s0k = 0.5 if pers == 'aggr' else 1.0
        if ents:
            E = np.array([[e[0], e[1]] for e in ents])
            D = np.linalg.norm(P[:, None, :] - E[None, :, :], axis=2)
            ks = np.argmin(D, axis=0)
            jam = EXPERT_FIX_E1_UNJAM and me_id > 0 and self._still.get(me_id, 0.0) >= UNJAM_S
            for m, e in enumerate(ents):
                k = ks[m]; d = D[k, m]
                if jam and e[4] != 0 and abs(e[3]) < 0.3 and (abs(wrap(e[2] - T[k])) >= 1.05 or ss[k] - s - CAR_L < 0.5):
                    continue   # e1: NPC gridlock breaker (crossing or overlapping stopped NPC)
                thr = 3.0 if (e[4] == 0 and me_id != 0 and ib(E[m], 3.0)) else 2.0
                if d > thr or k == 0 and d > 1.0:
                    continue
                along = ss[k] - s
                diff = wrap(e[2] - T[k])
                if abs(diff) < 1.05:
                    obs.append((along - CAR_L, e[3] * math.cos(diff), 2.0 * s0k))
                elif along < 20 and (ib(E[m]) or ib(P[k])):
                    if np.linalg.norm(E[m] - P[k]) < along or e[4] == 0 and me_id != 0:
                        obs.append((along - CAR_L / 2 - 2.5, 0.0, 1.0 * s0k))
            if me_id == 0 and self.defensive:   # predictive following: where will nearby cars be in 0.8 s (cut-ins)
                Ep = np.array([[e[0] + e[3] * 0.8 * math.cos(e[2]), e[1] + e[3] * 0.8 * math.sin(e[2])] for e in ents])
                Dp = np.linalg.norm(P[:, None, :] - Ep[None, :, :], axis=2); kp = np.argmin(Dp, axis=0)
                for m, e in enumerate(ents):
                    k = kp[m]
                    if Dp[k, m] < 1.8 and k > 0 and abs(wrap(e[2] - T[k])) < 1.05 and D[ks[m], m] > 2.0:
                        obs.append((ss[k] - s - CAR_L - 0.8 * e[3], e[3], 2.5))
                # do not ride up beside a slower moving car in the neighbouring lane near a junction (it may merge)
                x_ = r.next_crossing(s)
                if x_['s_stop'] - (s + CAR_L / 2) < 45 and s < x_['s_box0']:
                    hy = float(T[0]); fw = np.array([math.cos(hy), math.sin(hy)]); lf = np.array([-fw[1], fw[0]])
                    for m, e in enumerate(ents):
                        rel = E[m] - P[0]; lon = rel @ fw; lat_ = rel @ lf
                        if 0.0 < lon < 12.0 and 2.3 < abs(lat_) < 4.8 and abs(wrap(e[2] - hy)) < 0.4 and 1.0 < e[3] < v - 0.5:
                            obs.append((lon - CAR_L - 0.5, e[3], 2.0))
        peds = self.perc_peds if (me_id == 0 and sim.PERCEPTION) else self.peds
        for pd in peds:
            best = None
            for tt in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                q = pd['p'] + pd['vel'] * tt
                d = np.linalg.norm(P - q, axis=1); k = int(np.argmin(d))
                if d[k] < 2.2 and ss[k] - s > CAR_L / 2 - 0.5:
                    al = ss[k] - s
                    best = al if best is None else min(best, al)
            if best is not None:
                obs.append((best - CAR_L / 2 - 1.5, 0.0, 0.5))
        front = s + CAR_L / 2
        for x in r.crossings:
            if front < x['s_stop'] + 1.0:     # only the next stop line matters
                col = self.xcolor(x, lights); dist = x['s_stop'] - front
                bdec = 5.0 if pers == 'aggr' else 3.0
                stop = col == RED or (col == YELLOW and dist >= 0 and v * v / (2 * bdec) <= dist + 0.5)
                if pers == 'redrun' and (col == YELLOW or (col == RED and self._young_red(x))):
                    stop = False
                if not stop and x['turn'] == 0 and x['opp'] is not None and self._busy(x, me_id, lights[x['opp']][0]):
                    stop = True
                if not stop and me_id == 0 and self.defensive and self._runner_threat(x, lights):
                    stop = True
                if not stop and EXPERT_FIX_E1_GYIELD and self._yield_sp(x, me_id, lights):
                    stop = True
                if stop:
                    obs.append((max(dist, 0.05), 0.0, 0.5))
                break
            wait = x['s_box0'] + 0.25 * (x['s_box1'] - x['s_box0'])
            if x['turn'] == 0 and x['opp'] is not None and front < wait:
                if lights[x['opp']][0] != RED and self._busy(x, me_id, lights[x['opp']][0]):
                    obs.append((max(wait - front, 0.05), 0.0, 0.5))
                break
            if s < x['s_box1']:
                break
        return obs

    def _runner_threat(self, x, lights):
        """Defensive: a visible crossing car that cannot (or will not) stop for its red/yellow and reaches the box soon."""
        for c in self.perc_cars:
            for y in c['r'].crossings:
                if y['j'] != x['j'] or y['ain'] == x['ain']:
                    continue
                dist = y['s_stop'] - (c['s'] + CAR_L / 2)
                if dist < -1.0 or c['v'] < 3.0 or y['s_box0'] - c['s'] > 4.5 * c['v']:
                    continue
                if self.xcolor(y, lights) != GREEN and c['v'] ** 2 / (2 * max(dist, 0.1)) > 3.5:
                    return True
        return False

    def _sp_conf(self, x, y):
        k = (id(x['conn']), id(y['conn']))
        cc = self.mp.__dict__.setdefault('_spc', {})
        if k not in cc:
            a, b = x['conn'], y['conn']
            cc[k] = bool(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)) < 2.5)
        return cc[k]

    def _yield_sp(self, x, me_id, lights):
        """e1: give way to a conflicting movement (paths cross or merge in the box) of ANOTHER, NON-opposite approach of the same
        junction that may go now (Y / 5-way / any geometry where two non-opposite arms share a phase). The opposite approach keeps the
        old rule (_busy). Priority: straight > right > left; equal -> the car coming from my right goes first."""
        A = self.mp.A; hx = A[x['ain']].phi + math.pi; rk = RANK[x['turn']]
        jam = EXPERT_FIX_E1_UNJAM and me_id > 0 and self._still.get(me_id, 0.0) >= UNJAM_S
        if me_id == 0 and sim.PERCEPTION:
            others = self.perc_cars
        else:
            others = self.cars + ([dict(id=0, r=self.route, s=self.ego['s'], v=self.ego['v'])] if self.ego is not None else [])
        for c in others:
            if c['id'] == me_id or (jam and c['id'] != 0 and c['v'] < 0.3):
                continue
            for y in c['r'].crossings:
                if y['j'] != x['j'] or y['ain'] == x['ain'] or y['ain'] == x['opp'] or x['ain'] == y['opp']:
                    continue
                if not self._sp_conf(x, y):
                    continue
                ry = RANK[y['turn']]
                if ry < rk or (ry == rk and wrap(A[y['ain']].phi + math.pi - hx) <= 0):
                    continue
                s, v = c['s'], c['v']
                if y['s_box0'] - 2 < s < y['s_box0'] + (y['s_box1'] - y['s_box0']) * 0.8:
                    return True
                if y['s_stop'] - 60 < s <= y['s_box0'] - 2:
                    col = self.xcolor(y, lights); d = y['s_stop'] - (s + CAR_L / 2)
                    if d > 0 and (col == RED or (col == YELLOW and v * v / 6.0 <= d + 0.5)):
                        continue
                    if (y['s_box0'] - s) / max(v, 0.5) < 6.0:
                        return True
        return False

    def _busy(self, x, me_id, col):
        if me_id == 0 and sim.PERCEPTION:
            others = self.perc_cars
        else:
            others = self.cars + ([dict(id=0, r=self.route, s=self.ego['s'], v=self.ego['v'])] if self.ego is not None else [])
        jam = EXPERT_FIX_E1_UNJAM and me_id > 0 and self._still.get(me_id, 0.0) >= UNJAM_S
        for c in others:
            if c['id'] == me_id or (jam and c['id'] != 0 and c['v'] < 0.3):
                continue
            for y in c['r'].crossings:
                if y['ain'] != x['opp'] or y['turn'] == 0:
                    continue
                s, v = c['s'], c['v']
                if y['s_box0'] - 2 < s < y['s_box0'] + (y['s_box1'] - y['s_box0']) * 0.8:
                    return True
                if y['s_stop'] - 60 < s <= y['s_box0'] - 2:
                    d = y['s_stop'] - (s + CAR_L / 2)
                    if d > 0 and (col == RED or (col == YELLOW and v * v / 6.0 <= d + 0.5)):
                        continue
                    if (y['s_box0'] - s) / max(v, 0.5) < 7.5:
                        return True
        return False

    def perceive(self):
        super().perceive()
        if hasattr(self, 'first_seen'):
            for c in self.perc_cars:
                if c['vis'] == 1:
                    self.first_seen.setdefault(('c', c['id']), self.t)
            for p in self.perc_peds:
                if p['vis'] == 1:
                    self.first_seen.setdefault(('p', p['id']), self.t)

    def _step_world(self):
        lights = self.lights(); mp = self.mp
        acc = []
        for c in self.cars:
            obs = self.obstacles(c['r'], c['s'], c['v'], c['id'], lights)
            pers = c['pers']
            if pers == 'distr':   # late reaction: acts on what it saw ~0.8 s ago; sometimes brakes for nothing
                c['ohist'].append(obs); c['ohist'] = c['ohist'][-9:]; obs = c['ohist'][0]
            if pers == 'aggr':
                a = idm(c['v'], min(c['vd'], c['r'].vmax(c['s']) * 1.15), obs, amax=3.0, T=0.7)
            else:
                a = idm(c['v'], min(c['vd'], c['r'].vmax(c['s'])), obs)
            if pers == 'distr' and self.t < c['brake_until']:
                a = -6.0
            acc.append(a)
        for c, a in zip(self.cars, acc):
            f0 = c['s'] + CAR_L / 2
            c['v'] = max(0.0, c['v'] + a * DT); c['s'] += c['v'] * DT
            c['p'] = c['r'].pos(c['s']); c['yaw'] = float(c['r'].heading(c['s']))
            self._still[c['id']] = self._still.get(c['id'], 0.0) + DT if c['v'] < 0.1 else 0.0
            if c['viol_t'] is None and c['pers'] in ('redrun', 'aggr'):
                for x in c['r'].crossings:
                    if f0 < x['s_stop'] + 1.0 <= c['s'] + CAR_L / 2 and self.xcolor(x, lights) == RED:
                        c['viol_t'] = self.t; c['ran_red'] = True
            if c['viol_t'] is None and c['pers'] == 'cutin' and c['s'] > c['r'].merge_s:
                c['viol_t'] = self.t
        self.cars = [c for c in self.cars if c['s'] < c['r'].length - 1]
        self._byid = {c['id']: c for c in self.cars}
        ents = self.entities(-1)
        for pd in self.peds:
            nxt = pd['p'] + pd['vel'] * 1.0
            blocked = pd.get('pers') != 'dash' and any(np.min(np.linalg.norm(car_circles(e[0], e[1], e[2]) - nxt, axis=1)) < 1.5 for e in ents
                                                         if abs(e[0] - nxt[0]) < 6 and abs(e[1] - nxt[1]) < 6)
            if not blocked:
                pd['p'] = pd['p'] + pd['vel'] * DT; pd['left'] -= np.linalg.norm(pd['vel']) * DT
        self.peds = [p for p in self.peds if p['left'] > 0]
        nE = len(mp.entries); nA = len(mp.A)
        u = self.rng.uniform(size=nE); vs = self.rng.uniform(5, 9, size=nE)
        tus = self.rng.uniform(size=nE); vds = self.rng.uniform(8, 11, size=nE)
        if self.pmix:
            pc = self.prng.uniform(size=nE); pp = self.prng.uniform(size=nA); pph = self.prng.uniform(size=nA)
            pb = self.prng.uniform(size=len(self.cars))
            for c, b in zip(self.cars, pb):     # distracted drivers: random phantom braking
                if c['pers'] == 'distr' and self.t > c['brake_until'] + 4.0 and b < 0.004:
                    c['brake_until'] = self.t + 1.5
                    if c['viol_t'] is None:
                        c['viol_t'] = self.t
        for i, e in enumerate(mp.entries):
            if u[i] < self.density * DT:
                sp = e.lane(e.length, e.lo, True)
                if all(math.hypot(q[0] - sp[0], q[1] - sp[1]) > 15 for q in self.entities(-1)):
                    self._pend = PERS_CAR[int(np.searchsorted(np.cumsum(self.pmix['car']), pc[i]))] if self.pmix else None
                    self._add_car(e, 0.0, vs[i], tus[i], vds[i]); self._pend = None
        pu = self.rng.uniform(size=nA); pdir = self.rng.uniform(size=nA); psp = self.rng.uniform(1.1, 1.6, size=nA)
        for k, a in enumerate(mp.A):
            pers = PERS_PED[int(np.searchsorted(np.cumsum(self.pmix['ped']), pp[k]))] if self.pmix else 'normal'
            walk = axis_phase(1 - a.group, self.t, self.offsets[a.j]) < 4.0
            if pers == 'dash':   # dashers cross whenever (rarer), fast
                if pu[k] < self.ped_rate * DT * 0.4:
                    self._add_ped(a, 1.0 if pdir[k] < 0.5 else -1.0, 2.6 + 0.6 * pph[k], 'dash', viol=not walk)
            elif pu[k] < self.ped_rate * DT and walk:
                self._add_ped(a, 1.0 if pdir[k] < 0.5 else -1.0, psp[k] * (0.55 if pers == 'slow' else 1.0), pers)
        self.t += DT

    def cw(self, a):
        J = self.mp.J[a.j]; w = a.tan(J['cw_c'])
        return a.cl(J['cw_c']), np.array([w[1], -w[0]]), a.road_half + 2.5

    def _add_ped(self, a, sgn, speed, pers='normal', viol=False):
        c, p, half = self.cw(a)
        self.next_pid += 1
        self.peds.append(dict(id=self.next_pid, p=c - sgn * half * p, vel=sgn * p * speed, left=2 * half, pers=pers,
                              viol_t=self.t if viol else None))

    # ---------- deliberate near-accidents, timed against the ego ----------
    def _ambush(self):
        r = self.route; e = self.ego; front = e['s'] + CAR_L / 2
        x = r.next_crossing(e['s']); to_line = x['s_stop'] - front
        L = self.lights(); mp = self.mp; ai = mp.A[x['ain']]
        if self.ambush == 'redrun' and 18 < to_line < 32 and self.xcolor(x, L) == GREEN:
            cands = [a for a in mp.J[x['j']]['apps'] if a.entry and a.group != ai.group]
            if cands:
                a = cands[int(self.prng.uniform() * len(cands))]
                rr = mp.npc_route(a, 0.5)
                y = rr.crossings[0]; eta = (x['s_box0'] - e['s']) / max(e['v'], 3.0)
                s_c = y['s_box0'] - 10.0 * (eta + 0.3)
                if s_c > 0:
                    self.cars = [c for c in self.cars if not (c['r'].chain[0][0] is a and abs(c['s'] - s_c) < 12)]
                    c = self._add_car(a, s_c, 10.0, 0.5, 10.5, pers='redrun', route=rr); c['amb'] = True
            self.amb_done = True
        elif self.ambush == 'cutin' and r.crossings.index(x) == 0 and 24 < to_line < 42:
            kind_tu = 0.1 if x['turn'] == 0 else 0.6
            cr = mp.cut_route(ai, kind_tu)
            if cr is not None:
                s_c = e['s'] + 9.0
                if cr.merge_s > s_c + 2:
                    self.cars = [c for c in self.cars if np.linalg.norm(c['p'] - cr.pos(s_c)) > 7]
                    c = self._add_car(ai, s_c, max(2.0, 0.6 * e['v']), 0.5, max(4.0, 0.6 * e['v']), pers='cutin', route=cr); c['amb'] = True
            self.amb_done = True
        elif self.ambush == 'distr' and 30 < to_line < 60:
            s_c = e['s'] + 16.0; p = r.pos(s_c)
            if all(np.linalg.norm(c['p'] - p) > 9 for c in self.cars):
                c = self._add_car(ai, s_c, e['v'], 0.5, max(e['v'], 6.0), pers='distr', route=r)
                c['brake_at'] = self.t + 1.5; c['amb'] = True
            self.amb_done = True

    def _fault(self, kind, ag):
        """Was a collision the ego's fault? Not at fault if: the ego was (nearly) stopped, it was hit from behind,
        or a rule-breaking agent appeared/started too late for the ego to stop (6 m/s^2 + 0.3 s reaction)."""
        e = self.ego; v_prev = self.hist[-2][2] if len(self.hist) > 1 else e['v']
        if v_prev < 0.5:
            return False, 'hit while stopped'
        if kind == 'car':
            fw = np.array([math.cos(e['yaw']), math.sin(e['yaw'])]); rel = ag['p'] - np.array([e['x'], e['y']])
            if rel @ fw < -1.5 and abs(wrap(ag['yaw'] - e['yaw'])) < 0.7:
                return False, 'rear-ended'
            if ag.get('pers') == 'cutin' and ag.get('viol_t') is not None and rel @ fw < CAR_L * 0.8:
                return False, 'side-swiped by merging car'   # it moved into the ego's side; braking cannot help
        if ag.get('viol_t') is not None:
            seen = self.first_seen.get(('c' if kind == 'car' else 'p', ag['id']))
            t0 = max(ag['viol_t'], seen) if seen is not None else self.t
            h = [q for q in self.hist if q[0] >= t0 - 1e-6]
            if not h:
                return False, 'unseen violator'
            _, s0_, v0_ = h[0]
            need = v0_ ** 2 / (2 * 6.0) + v0_ * 0.3
            if need > (e['s'] - s0_) + 0.5:
                return False, f'{ag.get("pers")} too late to stop'
            return True, f'{ag.get("pers")} (avoidable)'
        return True, 'ego fault'

    def step(self, wps):
        steer, acc = self.control(wps)
        e = self.ego
        nz = self.rng.normal(size=3); ku = self.rng.uniform()
        if self.dart > 0:
            self.dart_steer = 0.9 * self.dart_steer + 0.012 * min(self.dart, 1.5) * nz[0]
            steer += self.dart_steer
            if ku < 0.01 * self.dart and e['v'] > 1.0:
                lim = 0.6 if self.dart <= 1.0 else 1.0
                c, s_ = math.cos(e['yaw']), math.sin(e['yaw']); off = float(np.clip(0.35 * math.sqrt(max(self.dart, 1.0)) * nz[1], -lim, lim))
                e['x'] -= s_ * off; e['y'] += c * off; e['yaw'] = float(wrap(e['yaw'] + float(np.clip(0.05 * nz[2], -0.1, 0.1))))
        lights = self.lights()
        e['steer'] = steer
        e['x'] += e['v'] * math.cos(e['yaw']) * DT; e['y'] += e['v'] * math.sin(e['yaw']) * DT
        e['yaw'] = float(wrap(e['yaw'] + e['v'] / sim.WHEELBASE * math.tan(steer) * DT))
        e['v'] = max(0.0, min(15.0, e['v'] + acc * DT))
        s_prev = e['s']
        e['s'], lat = self.route.project(np.array([e['x'], e['y']]), e['s'])
        r = self.route
        f0, f1 = s_prev + CAR_L / 2, e['s'] + CAR_L / 2
        for x in r.crossings:
            col = self.xcolor(x, lights)
            if f0 < x['s_stop'] + 1.0 <= f1 and col == RED:
                self.ev['red'] += 1; self.events.append(dict(t=self.step_i, type='red'))
            if f1 < x['s_stop'] + 0.5 and col == RED:
                self.saw_red = True
        if self.jay is not None and not self.jay['done']:
            x0 = r.crossings[0]
            s_cw = x0['s_cw_in'] if self.jay['entry'] else x0['s_cw_out']
            if s_cw - e['s'] < self.jay['trig']:
                a = self.mp.A[x0['ain'] if self.jay['entry'] else x0['aout']]
                c, p, _ = self.cw(a); lp = r.pos(s_cw)
                sgn = -1.0 if np.dot(lp - c, p) > 0 else 1.0
                dash = self.jay.get('dash', False)
                self._add_ped(a, sgn, self.jay['speed'], 'dash' if dash else 'normal', viol=dash); self.jay['done'] = True
                if dash:
                    self.peds[-1]['amb'] = True
        if self.ambush and not self.amb_done and self.ambush != 'dash':
            self._ambush()
        for c in self.cars:
            if c.get('brake_at') is not None and self.t >= c['brake_at']:
                c['brake_until'] = self.t + 1.6; c['viol_t'] = self.t; c['brake_at'] = None
        self._step_world()
        self.step_i += 1
        self.perceive()
        self.hist.append((self.t, e['s'], e['v']))
        self.speed_sum += e['v']
        ex = np.array([e['x'], e['y']])
        for c in self.cars:   # rule-breaking agents that came close to the ego (episode tags)
            if c['pers'] != 'normal' and (c['viol_t'] is not None or c['pers'] == 'aggr') and np.linalg.norm(c['p'] - ex) < 25:
                self.near.add(c['pers'])
        for p in self.peds:
            if p.get('pers') == 'dash' and np.linalg.norm(p['p'] - ex) < 25:
                self.near.add('dash')
        ec = car_circles(e['x'], e['y'], e['yaw'])
        for c in self.cars:
            if np.linalg.norm(c['p'] - ec[1]) < 7 and np.min(np.linalg.norm(ec[:, None] - car_circles(c['p'][0], c['p'][1], c['yaw'])[None], axis=2)) < 1.9:
                fault, why = self._fault('car', c)
                self.ev['collision_car'] = 1; self.ev['coll_fault' if fault else 'coll_unavoid'] = 1
                self.events.append(dict(t=self.step_i, type='collision_car', fault=fault, why=why, other=c['pers'])); self.done = True; break
        for pd in self.peds:
            dmin = float(np.min(np.linalg.norm(ec - pd['p'], axis=1)))
            self.min_ped_dist = min(self.min_ped_dist, dmin)
            if dmin < 0.95 + 0.35:
                if EXPERT_FIX_E1_PEDPASS and len(self.hist) >= 6 and all(abs(q[2]) < 0.1 for q in self.hist[-6:]):
                    continue   # e1: a standing car cannot hit anyone; the pedestrian walks around it
                fault, why = self._fault('ped', pd)
                self.ev['collision_ped'] = 1; self.ev['coll_fault' if fault else 'coll_unavoid'] = 1
                self.events.append(dict(t=self.step_i, type='collision_ped', fault=fault, why=why, other=pd.get('pers'))); self.done = True; break
        if abs(lat) > 3.5:
            self.ev['off_route'] = 1; self.events.append(dict(t=self.step_i, type='off_route')); self.done = True
        if e['s'] >= r.s_goal:
            self.ev['completed'] = 1; self.done = True
        if self.step_i >= (max(self.mp.max_steps, 1200) if EXPERT_FIX_E1_BUDGET else self.mp.max_steps):
            self.done = True
        return self.done


def caution_cap(w):
    """Defensive speed cap: visible pedestrians at/near a crosswalk the ego will cross within 25 m -> slow to 4-7.75 m/s."""
    cap = 99.0; front = w.ego['s'] + CAR_L / 2
    for x in w.route.crossings:
        for s_cw, ai in ((x['s_cw_in'], x['ain']), (x['s_cw_out'], x['aout'])):
            ahead = s_cw - front
            if not (-2 < ahead < 25):
                continue
            c, p, half = w.cw(w.mp.A[ai]); n = np.array([-p[1], p[0]])
            for pd in w.perc_peds:
                rel = pd['p'] - c
                if abs(rel @ p) < half + 2.0 and abs(rel @ n) < 3.5:
                    cap = min(cap, 4.0 + 0.15 * max(ahead, 0))
    return cap


def expert_plan_g(w):
    """sim.expert_plan with the r4 defensive extras when w.defensive: longer headway (1.5 s) and the crosswalk cap."""
    if not getattr(w, 'defensive', False):
        return sim.expert_plan(w)
    e = w.ego; r = w.route
    s, v = e['s'], e['v']
    obs = w.obstacles(r, s, v, 0, w.lights()); cap = caution_cap(w)
    s0_ = s; out = []
    for i in range(1, 41):
        cur = [(g + vo * (i - 1) * DT - (s - s0_), vo, z) for g, vo, z in obs]
        a = idm(v, min(r.vmax(s), cap), cur, b=3.0, T=1.5)
        v = max(0.0, v + a * DT); s += v * DT
        if i % 5 == 0:
            out.append(s)
    P = r.pos(np.array(out))
    return sim.to_ego(P, e['x'], e['y'], e['yaw'])


# ---------------- the held-out maps ----------------
D2R = math.pi / 180


def _four(c=(0, 0), H=7.0, **kw):
    return dict(c=c, H=H, apps=[dict(phi=-math.pi / 2, group=0, **kw), dict(phi=math.pi, group=1, **kw),
                                dict(phi=math.pi / 2, group=0, **kw), dict(phi=0.0, group=1, **kw)])


def make_maps():
    M = {}
    M['ctrl'] = GMap('ctrl', '대조군: 기본 4갈래 (일반 코드로 재구성)', [_four()],
                     note='control: the training layout rebuilt with this generic code (separates code effects from new-road effects)')
    M['tee'] = GMap('tee', 'T자 교차로 (3갈래)', [dict(c=(0, 0), H=7.0, apps=[
        dict(phi=-math.pi / 2, group=1), dict(phi=math.pi, group=0), dict(phi=0.0, group=0)])],
        note='main road W-E (phase group 0), stem from the south (group 1)')
    M['skew'] = GMap('skew', '비스듬한 교차로 (70°/110°)', [dict(c=(0, 0), H=9.5, apps=[
        dict(phi=-math.pi / 2, group=0), dict(phi=200 * D2R, group=1), dict(phi=math.pi / 2, group=0), dict(phi=20 * D2R, group=1)])],
        note='N-S road crossed by a road tilted 20 deg -> 70/110 deg corners; bigger box (H 9.5)')
    M['narrow'] = GMap('narrow', '좁은 차로 3.0 m · 짧은 좌회전 차로 22 m',
                       [_four(H=6.25, lo=3.0, pocket=22.0, taper=8.0)], note='lane width 3.0 m (was 3.5), pocket 22 m (was 40)')
    M['double'] = GMap('double', '연속 교차로 2개 (120 m 간격, 신호 독립)',
                       [dict(c=(0, 0), H=7.0, apps=[dict(phi=-math.pi / 2, group=0), dict(phi=math.pi, group=1),
                                                    dict(phi=math.pi / 2, group=0, length=120.0, key='A_n'), dict(phi=0.0, group=1)]),
                        dict(c=(0, 120), H=7.0, apps=[dict(phi=-math.pi / 2, group=0, length=120.0, key='B_s'), dict(phi=math.pi, group=1),
                                                      dict(phi=math.pi / 2, group=0), dict(phi=0.0, group=1)])],
                       links=[('A_n', 'B_s')], max_steps=1200, warmup=150,
                       ego_filter=lambda r: len(r.crossings) == 2, note='ego routes always pass both junctions')
    M['curve'] = GMap('curve', '굽은 진입로 뒤 교차로',
                      [dict(c=(0, 0), H=7.0, apps=[dict(phi=-math.pi / 2, group=0, length=90.0, curve=(28.0, 70.0, -40 * D2R)),
                                                   dict(phi=math.pi, group=1, length=90.0, curve=(28.0, 70.0, -40 * D2R)),
                                                   dict(phi=math.pi / 2, group=0), dict(phi=0.0, group=1)])],
                      ego_filter=lambda r: r.a in (0, 1), note='south and west arms bend 40 deg (R 70 m) 28 m before the box; ego enters on a bent arm')
    return M


MAPS = make_maps()


# ---------------- student inputs on a generic map ----------------
def lane_chunks_g(mp):
    """Same token semantics as sim.lane_chunks: type 0 inbound (through lane, left pocket), 1 connector, 2 outbound;
    route mask (R, C). Link roads: each junction gets the half nearest to it (no duplicate chunks)."""
    pts, typ, owner = [], [], []

    def chunks(f, d0, d1):   # polyline f(d) from d0 to d1 in ~20 m chunks of 10 points
        n = max(1, int(round(abs(d1 - d0) / 20.0))); ks = np.linspace(d0, d1, n + 1)
        return [np.array([f(q) for q in np.linspace(a, b, 10)]) for a, b in zip(ks[:-1], ks[1:])]
    for a in mp.A:
        H = mp.J[a.j]['H']; far = a.length / 2 if a.partner is not None else a.length
        for c in chunks(lambda d: a.lane(d, a.lo, True), far, H):
            pts.append(c); typ.append(0); owner.append(('in', a.idx, 1))
        for c in chunks(lambda d: a.lane(d, a.off(d, True), True), min(far, H + a.pocket + a.taper + 2), H):
            pts.append(c); typ.append(0); owner.append(('in', a.idx, 0))
        for c in chunks(lambda d: a.lane(d, a.lo, False), H, far):
            pts.append(c); typ.append(2); owner.append(('out', a.idx, 0))
    conn_key = {}
    for r in mp.routes:
        for x in r.crossings:
            key = (x['ain'], x['aout'])
            if key not in conn_key:
                cp = x['conn']; cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cp, axis=0), axis=1))])
                q = np.linspace(0, cum[-1], 10)
                conn_key[key] = len(pts); pts.append(np.stack([np.interp(q, cum, cp[:, 0]), np.interp(q, cum, cp[:, 1])], 1))
                typ.append(1); owner.append(('conn', key, 0))
    mask = np.zeros((len(mp.routes), len(pts)), np.float32)
    for r in mp.routes:
        for x in r.crossings:
            for j, (kind, key, sub) in enumerate(owner):
                if (kind == 'in' and key == x['ain'] and (sub == 1 or x['turn'] == 0)) or (kind == 'out' and key == x['aout']) \
                        or (kind == 'conn' and key == (x['ain'], x['aout'])):
                    mask[r.id, j] = 1
    return np.array(pts, np.float32), np.array(typ, np.int64), mask


def sig_static_g(mp):
    """Per approach: main head at the through-lane stop point, left arrow at the pocket stop point."""
    pos, head, left = [], [], []
    for a in mp.A:
        sd = mp.J[a.j]['stop_d']; t = a.tan(sd); h = math.atan2(-t[1], -t[0])
        pos += [a.lane(sd, a.lo, True), a.lane(sd, 0.0, True)]; head += [h, h]; left += [0.0, 1.0]
    return np.array(pos, np.float32), np.array(head, np.float32), np.array(left, np.float32)


_TOK = {}


def map_tensors(mp):
    import torch
    if mp.name not in _TOK:
        lp, lt, lm = lane_chunks_g(mp); sp, sh, sl = sig_static_g(mp)
        _TOK[mp.name] = dict(lane_pts=torch.tensor(lp), lane_type=torch.nn.functional.one_hot(torch.tensor(lt), 3).float(),
                             route_mask=torch.tensor(lm), sig_pos=torch.tensor(sp), sig_head=torch.tensor(sh), sig_left=torch.tensor(sl))
    return _TOK[mp.name]


def build_tokens_g(b, M, sig_range=80.0):
    """Generic version of model.build_tokens (batch 1, no augmentation). b: ego(1,4) cars car_m peds ped_m stopd(1,)
    cmd(1,) own(1,) sigcol(1,S) lane_route(1,C)."""
    import torch
    import model as mdl
    F = torch.nn.functional
    ego = b['ego']; B = ego.shape[0]
    ex, ey, yaw, v = ego[:, 0], ego[:, 1], ego[:, 2], ego[:, 3]
    c, s = torch.cos(yaw), torch.sin(yaw)
    E = lambda P: mdl.to_ego(P, ex.view(-1, *([1] * (P.dim() - 2))), ey.view(-1, *([1] * (P.dim() - 2))),
                             c.view(-1, *([1] * (P.dim() - 2))), s.view(-1, *([1] * (P.dim() - 2))))
    ego_tok = torch.cat([(v / 10).unsqueeze(1), F.one_hot(b['cmd'], 3).float(), (b['stopd'] / mdl.SC).clamp(-1, 2).unsqueeze(1),
                         F.one_hot(b['own'], 3).float()], 1)
    lp = E(M['lane_pts'].unsqueeze(0).expand(B, -1, -1, -1))
    dmin = lp.norm(dim=-1).min(-1).values
    lane_tok = torch.cat([(lp / mdl.SC).flatten(2), M['lane_type'].unsqueeze(0).expand(B, -1, -1), b['lane_route'].unsqueeze(-1)], -1)
    near = dmin.topk(min(mdl.MAX_LANES, dmin.shape[1]), dim=1, largest=False).indices
    lane_tok = torch.gather(lane_tok, 1, near.unsqueeze(-1).expand(-1, -1, lane_tok.shape[-1]))
    lane_far = torch.gather(dmin, 1, near) > 60
    cars, cm, peds, pm = b['cars'], b['car_m'], b['peds'], b['ped_m']
    cp = E(cars[..., :2]); dyaw = cars[..., 2] - yaw.unsqueeze(1)
    car_tok = torch.cat([cp / mdl.SC, torch.cos(dyaw).unsqueeze(-1), torch.sin(dyaw).unsqueeze(-1), (cars[..., 3:4] / 10)], -1)
    pp = E(peds[..., :2])
    pv = torch.stack([c.unsqueeze(1) * peds[..., 2] + s.unsqueeze(1) * peds[..., 3],
                      -s.unsqueeze(1) * peds[..., 2] + c.unsqueeze(1) * peds[..., 3]], -1)
    ped_tok = torch.cat([pp / mdl.SC, pv / 2], -1)
    sp = E(M['sig_pos'].unsqueeze(0).expand(B, -1, -1))
    sh = M['sig_head'].unsqueeze(0) - yaw.unsqueeze(1)
    sig_tok = torch.cat([sp / mdl.SC, torch.cos(sh).unsqueeze(-1), torch.sin(sh).unsqueeze(-1),
                         F.one_hot(b['sigcol'], 3).float(), M['sig_left'].view(1, -1, 1).expand(B, -1, -1)], -1)
    toks = dict(ego=ego_tok.unsqueeze(1), lane=lane_tok, car=car_tok, ped=ped_tok, sig=sig_tok)
    pad = dict(ego=torch.zeros(B, 1, dtype=torch.bool), lane=lane_far, car=cm < 0.5, ped=pm < 0.5, sig=sp.norm(dim=-1) > sig_range)
    return toks, pad


def batch_g(net, w):
    import torch
    o = sim.observe(w, car_r=net.view, max_cars=net.max_cars, ped_r=net.ped_r, perceived=net.perceived)
    r = w.route; x = r.next_crossing(w.ego['s']); L = o['lights']
    b = {k: torch.as_tensor(np.asarray(o[k])).unsqueeze(0).float() for k in ('ego', 'cars', 'car_m', 'peds', 'ped_m')}
    b['stopd'] = torch.tensor([x['s_stop'] - (w.ego['s'] + CAR_L / 2)], dtype=torch.float32)
    b['cmd'] = torch.tensor([x['turn']]); b['own'] = torch.tensor([int(L[x['ain']][1 if x['turn'] == 0 else 0])])
    b['sigcol'] = torch.tensor(np.asarray(L).reshape(1, -1), dtype=torch.long)
    b['lane_route'] = map_tensors(w.mp)['route_mask'][r.id].unsqueeze(0)
    return b


def plan_g(net, w):
    import torch
    with torch.no_grad():
        toks, pad = build_tokens_g(batch_g(net, w), map_tensors(w.mp), sig_range=net.view + 20)
        return net(toks, pad)[0].numpy().astype(np.float64)


# ---------------- procedural TRAINING maps (r4) ----------------
# Held-out test params are excluded: skew tilt 20 deg, lane 3.0 m / pocket 22 m, junction spacing 120 m,
# curve R 70 m / 40 deg. Training draws tilt from 8-15 or 26-34 deg, lane 3.2-3.9 m, pocket 28-50 m,
# spacing 92-110 or 132-150 m, curve angle 14-32 deg with R 45-110 m. Everything is randomly rotated.
def random_map(seed):
    g = np.random.default_rng(seed + 7_777_777)
    kind = ['four', 'tee', 'skew', 'curve', 'double'][int(np.searchsorted([0.28, 0.48, 0.68, 0.84, 1.0], g.uniform()))]
    lo = float(g.uniform(3.2, 3.9)); pocket = float(g.uniform(28, 50)); taper = float(g.uniform(9, 14))
    rot = float(g.uniform(-math.pi, math.pi)); rh = 1.5 * lo
    kw = dict(lo=lo, pocket=pocket, taper=taper)
    H4 = rh + 1.75
    def arms(phis, groups, H, c=(0, 0), extra=None):
        return dict(c=c, H=H, apps=[dict(phi=wrap(p + rot), group=gr, **kw, **((extra or {}).get(i, {}))) for i, (p, gr) in enumerate(zip(phis, groups))])
    P = math.pi
    if kind == 'four':
        js = [arms([-P / 2, P, P / 2, 0.0], [0, 1, 0, 1], H4)]; links = []; ms, wu = 600, 40
    elif kind == 'tee':
        k = int(g.integers(4)); base = [-P / 2, P, P / 2, 0.0]; keep = [i for i in range(4) if i != k]
        js = [arms([base[i] for i in keep], [0 if i % 2 == k % 2 else 1 for i in keep], H4)]; links = []; ms, wu = 600, 40
    elif kind == 'skew':
        tilt = float(g.uniform(8, 15) if g.uniform() < 0.5 else g.uniform(26, 34)) * D2R * (1 if g.uniform() < 0.5 else -1)
        ang = P / 2 - abs(tilt)
        H = max(H4, rh / math.tan(ang / 2) + 2.0)
        js = [arms([-P / 2, P + tilt, P / 2, tilt], [0, 1, 0, 1], H)]; links = []; ms, wu = 600, 40
    elif kind == 'curve':
        ncv = 1 + int(g.uniform() < 0.5); ex = {}
        for i in g.choice(4, ncv, replace=False):
            ex[int(i)] = dict(length=90.0, curve=(float(g.uniform(20, 35)), float(g.uniform(45, 110)),
                                                  float(g.uniform(14, 32)) * D2R * (1 if g.uniform() < 0.5 else -1)))
        js = [arms([-P / 2, P, P / 2, 0.0], [0, 1, 0, 1], H4, extra=ex)]; links = []; ms, wu = 600, 40
    else:
        D = float(g.uniform(92, 110) if g.uniform() < 0.5 else g.uniform(132, 150))
        c2 = (D * math.cos(rot + P / 2), D * math.sin(rot + P / 2))
        a = arms([-P / 2, P, P / 2, 0.0], [0, 1, 0, 1], H4, extra={2: dict(length=D, key='A_n')})
        b = arms([-P / 2, P, P / 2, 0.0], [0, 1, 0, 1], H4, c=c2, extra={0: dict(length=D, key='B_s')})
        js = [a, b]; links = [('A_n', 'B_s')]; ms, wu = 1200, 150
    return GMap(f'proc{seed}', f'procedural {kind}', js, links=links, max_steps=ms, warmup=wu, note=kind)
