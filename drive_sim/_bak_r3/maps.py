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
    def __init__(self, mp, chain, rid):
        self.id, self.chain = rid, chain
        raw, marks = [], []
        for k, (ai, ao) in enumerate(chain):
            J = mp.J[ai.j]; H = J['H']; turn = classify(ai, ao); left = turn == 0
            d_start = ai.length if k == 0 else ai.length - mp.J[chain[k - 1][1].j]['H']
            raw += [ai.lane(dd, ai.off(dd, left), True) for dd in np.arange(d_start, H, -0.5)]
            p_in = ai.lane(H, ai.off(H, left), True); u = -ai.tan(H)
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

    def in_box(self, p, m=0.5):
        return any(math.hypot(p[0] - J['c'][0], p[1] - J['c'][1]) < J['R'] + m for J in self.J)


class GWorld(sim.World):
    def __init__(self, mp, seed, dart=0.0):
        rng = np.random.default_rng(seed)
        self.mp, self.rng, self.seed, self.dart = mp, rng, seed, dart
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
        self.cars = []; self.next_id = 1; self.peds = []; self.next_pid = 0
        for e in mp.entries:
            s = rng.uniform(0, 15); lim = mp.npc_route(e, 0.5).crossings[0]['s_box0'] - 3
            while s < lim:
                self._add_car(e, s, rng.uniform(5, 9))
                s += rng.uniform(14, 40)
        self.ego = None
        for _ in range(mp.warmup):
            self._step_world()
        p = self.route.pos(s0); h0 = float(self.route.heading(s0))
        self.cars = [c for c in self.cars if not (np.linalg.norm(c['p'] - p) < 14 and abs(wrap(c['yaw'] - h0)) < 0.5)
                     and np.linalg.norm(c['p'] - p) > 4]
        self.ego = dict(x=p[0], y=p[1], yaw=h0, v=v0, steer=0.0, s=s0)
        self.ego_s_start = s0
        self.dart_steer = 0.0
        self.ev = dict(collision_car=0, collision_ped=0, red=0, off_route=0, completed=0)
        self.events = []; self.done = False; self.speed_sum = 0.0; self.saw_red = False
        self.min_ped_dist = 99.0
        self.trk_c, self.trk_p = {}, {}
        self.perceive()

    def _add_car(self, e, s, v, tu=None, vd=None):
        if tu is None:
            tu, vd = self.rng.uniform(), self.rng.uniform(8, 11)
        r = self.mp.npc_route(e, tu)
        self.cars.append(dict(id=self.next_id, r=r, s=s, v=v, vd=vd, p=r.pos(s), yaw=float(r.heading(s))))
        self.next_id += 1

    def lights(self):
        return [light_state(a.group, self.t, self.offsets[a.j]) for a in self.mp.A]

    @staticmethod
    def xcolor(x, lights):
        return lights[x['ain']][1 if x['turn'] == 0 else 0]

    def obstacles(self, r, s, v, me_id, lights):
        obs = []
        ss = s + np.arange(0, 40.01, 1.0)
        P = r.pos(ss); T = r.heading(ss)
        ents = self.entities(me_id); ib = self.mp.in_box
        if ents:
            E = np.array([[e[0], e[1]] for e in ents])
            D = np.linalg.norm(P[:, None, :] - E[None, :, :], axis=2)
            ks = np.argmin(D, axis=0)
            for m, e in enumerate(ents):
                k = ks[m]; d = D[k, m]
                thr = 3.0 if (e[4] == 0 and me_id != 0 and ib(E[m], 3.0)) else 2.0
                if d > thr or k == 0 and d > 1.0:
                    continue
                along = ss[k] - s
                diff = wrap(e[2] - T[k])
                if abs(diff) < 1.05:
                    obs.append((along - CAR_L, e[3] * math.cos(diff), 2.0))
                elif along < 20 and (ib(E[m]) or ib(P[k])):
                    if np.linalg.norm(E[m] - P[k]) < along or e[4] == 0 and me_id != 0:
                        obs.append((along - CAR_L / 2 - 2.5, 0.0, 1.0))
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
                stop = col == RED or (col == YELLOW and dist >= 0 and v * v / (2 * 3.0) <= dist + 0.5)   # past the line on yellow: go
                if not stop and x['turn'] == 0 and x['opp'] is not None and self._busy(x, me_id, lights[x['opp']][0]):
                    stop = True
                if stop:
                    obs.append((max(dist, 0.05), 0.0, 0.5))
                break
            # (maps.py fix) a permissive left that is already past the line re-checks oncoming traffic and waits inside
            # the box before the conflict area instead of committing (skew seed 200005 collision)
            wait = x['s_box0'] + 0.25 * (x['s_box1'] - x['s_box0'])
            if x['turn'] == 0 and x['opp'] is not None and front < wait:
                if lights[x['opp']][0] != RED and self._busy(x, me_id, lights[x['opp']][0]):
                    obs.append((max(wait - front, 0.05), 0.0, 0.5))
                break
            if s < x['s_box1']:
                break
        return obs

    def _busy(self, x, me_id, col):
        if me_id == 0 and sim.PERCEPTION:
            others = self.perc_cars
        else:
            others = self.cars + ([dict(id=0, r=self.route, s=self.ego['s'], v=self.ego['v'])] if self.ego is not None else [])
        for c in others:
            if c['id'] == me_id:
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

    def _step_world(self):
        lights = self.lights(); mp = self.mp
        acc = []
        for c in self.cars:
            obs = self.obstacles(c['r'], c['s'], c['v'], c['id'], lights)
            acc.append(idm(c['v'], min(c['vd'], c['r'].vmax(c['s'])), obs))
        for c, a in zip(self.cars, acc):
            c['v'] = max(0.0, c['v'] + a * DT); c['s'] += c['v'] * DT
            c['p'] = c['r'].pos(c['s']); c['yaw'] = float(c['r'].heading(c['s']))
        self.cars = [c for c in self.cars if c['s'] < c['r'].length - 1]
        ents = self.entities(-1)
        for pd in self.peds:
            nxt = pd['p'] + pd['vel'] * 1.0
            blocked = any(np.min(np.linalg.norm(car_circles(e[0], e[1], e[2]) - nxt, axis=1)) < 1.5 for e in ents
                          if abs(e[0] - nxt[0]) < 6 and abs(e[1] - nxt[1]) < 6)
            if not blocked:
                pd['p'] = pd['p'] + pd['vel'] * DT; pd['left'] -= np.linalg.norm(pd['vel']) * DT
        self.peds = [p for p in self.peds if p['left'] > 0]
        nE = len(mp.entries)
        u = self.rng.uniform(size=nE); vs = self.rng.uniform(5, 9, size=nE)
        tus = self.rng.uniform(size=nE); vds = self.rng.uniform(8, 11, size=nE)
        for i, e in enumerate(mp.entries):
            if u[i] < self.density * DT:
                sp = e.lane(e.length, e.lo, True)
                if all(math.hypot(q[0] - sp[0], q[1] - sp[1]) > 15 for q in self.entities(-1)):
                    self._add_car(e, 0.0, vs[i], tus[i], vds[i])
        nA = len(mp.A)
        pu = self.rng.uniform(size=nA); pdir = self.rng.uniform(size=nA); psp = self.rng.uniform(1.1, 1.6, size=nA)
        for k, a in enumerate(mp.A):
            if pu[k] < self.ped_rate * DT and axis_phase(1 - a.group, self.t, self.offsets[a.j]) < 4.0:
                self._add_ped(a, 1.0 if pdir[k] < 0.5 else -1.0, psp[k])
        self.t += DT

    def cw(self, a):
        J = self.mp.J[a.j]; w = a.tan(J['cw_c'])
        return a.cl(J['cw_c']), np.array([w[1], -w[0]]), a.road_half + 2.5

    def _add_ped(self, a, sgn, speed):
        c, p, half = self.cw(a)
        self.next_pid += 1
        self.peds.append(dict(id=self.next_pid, p=c - sgn * half * p, vel=sgn * p * speed, left=2 * half))

    def step(self, wps):
        steer, acc = self.control(wps)
        e = self.ego
        nz = self.rng.normal(size=3); ku = self.rng.uniform()
        if self.dart > 0:
            self.dart_steer = 0.9 * self.dart_steer + 0.012 * min(self.dart, 1.5) * nz[0]
            steer += self.dart_steer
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
                self._add_ped(a, sgn, self.jay['speed']); self.jay['done'] = True
        self._step_world()
        self.step_i += 1
        self.perceive()
        self.speed_sum += e['v']
        ec = car_circles(e['x'], e['y'], e['yaw'])
        for c in self.cars:
            if np.linalg.norm(c['p'] - ec[1]) < 7 and np.min(np.linalg.norm(ec[:, None] - car_circles(c['p'][0], c['p'][1], c['yaw'])[None], axis=2)) < 1.9:
                self.ev['collision_car'] = 1; self.events.append(dict(t=self.step_i, type='collision_car')); self.done = True; break
        for pd in self.peds:
            dmin = float(np.min(np.linalg.norm(ec - pd['p'], axis=1)))
            self.min_ped_dist = min(self.min_ped_dist, dmin)
            if dmin < 0.95 + 0.35:
                self.ev['collision_ped'] = 1; self.events.append(dict(t=self.step_i, type='collision_ped')); self.done = True; break
        if abs(lat) > 3.5:
            self.ev['off_route'] = 1; self.events.append(dict(t=self.step_i, type='off_route')); self.done = True
        if e['s'] >= r.s_goal:
            self.ev['completed'] = 1; self.done = True
        if self.step_i >= self.mp.max_steps:
            self.done = True
        return self.done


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
