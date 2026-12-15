"""Toy 4-way intersection world + rule-based expert + shared waypoint controller.
Units: meters, seconds. dt = 0.1 s. Right-hand traffic. Intersection centered at origin.
Approach a: 0 = from south heading +y, 1 = from west heading +x, 2 = from north heading -y, 3 = from east heading -x.
Turn: 0 = left, 1 = straight, 2 = right. Route id = a*3 + turn.
"""
import math
import numpy as np

DT = 0.1
LANE_W = 3.5
LO = 3.5               # through/right lane & outbound lane center offset from road axis (right of travel)
ROAD_HALF = 5.25       # each leg: outbound | left pocket (center) | through/right  -> 10.5 m wide
POCKET = 40.0          # left-turn pocket length measured from the box edge
TAPER = 12.0           # lateral shift length into the pocket
H = 7.0                # intersection box half size
LEG = 80.0             # road length from center
S_STOP_D = 12.5        # stop line distance from center
CW_C = 9.5             # crosswalk center distance from center (spans 8..11)
CW_HALF_LEN = 7.75     # crosswalk length/2 (road 5.25 + sidewalk)
ARROW_T, G_T, Y_T, AR_T = 4.0, 10.0, 3.0, 2.0
CYCLE = 2 * (G_T + Y_T + ARROW_T + 2.0 + AR_T)
CAR_L, CAR_W = 4.5, 1.9
WHEELBASE = 2.7
MAX_STEPS = 600
RES = 0.25
V_CRUISE = 10.0
DEADZONE = 0.5          # m over the 4 s plan; 0 disables (v2 behaviour)
PERCEPTION = True       # ego (expert + r3 student) sees only agents in range and in line of sight (+1 s track memory)
PERC_RANGE = 90.0
MEMORY_S = 1.0
GREEN, YELLOW, RED = 0, 1, 2

APPROACH_HEAD = [math.pi / 2, 0.0, -math.pi / 2, math.pi]
LEG_DIR = np.array([[0, -1], [-1, 0], [0, 1], [1, 0]], float)   # outward direction of leg k (approach k enters from leg k)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def axis_phase(axis, t, offset):
    ph = (t + offset) % CYCLE
    return (ph - axis * CYCLE / 2) % CYCLE


def light_state(a, t, offset):
    """(main, left_arrow) colors for approach a. Per axis: green (left permissive), main yellow while left
    stays green, protected (lagging) left arrow, left yellow, all-red; then the other axis."""
    ph = axis_phase(a % 2, t, offset)
    if ph < G_T:
        return GREEN, GREEN
    if ph < G_T + Y_T:
        return YELLOW, GREEN
    if ph < G_T + Y_T + ARROW_T:
        return RED, GREEN
    if ph < G_T + Y_T + ARROW_T + 2.0:
        return RED, YELLOW
    return RED, RED


def walk_ok(leg, t, offset):
    """Pedestrians crossing leg k walk parallel to the other axis' main green (start only early in it)."""
    return axis_phase(1 - leg % 2, t, offset) < 4.0


class Route:
    def __init__(self, a, turn):
        self.a, self.turn, self.id = a, turn, a * 3 + turn
        th = APPROACH_HEAD[a]
        u = np.array([math.cos(th), math.sin(th)]); r = np.array([math.sin(th), -math.cos(th)])
        phi = th + [math.pi / 2, 0.0, -math.pi / 2][turn]
        v = np.array([math.cos(phi), math.sin(phi)]); rv = np.array([math.sin(phi), -math.cos(phi)])
        def off(dd):  # lateral offset of the entry lane at distance dd from center
            if turn != 0 or dd > H + POCKET + TAPER:
                return LO
            if dd < H + POCKET:
                return 0.0
            f = (dd - H - POCKET) / TAPER
            return LO * (0.5 - 0.5 * math.cos(math.pi * f))
        entry = [-(LEG - t) * u + off(LEG - t) * r for t in np.arange(0, LEG - H, 0.5)]
        p_in = -H * u + off(H) * r; p_out = H * v + LO * rv
        if turn == 1:
            conn = [p_in + (p_out - p_in) * k for k in np.linspace(0, 1, 30)]
        else:
            corner = p_in + np.dot(p_out - p_in, u) * u
            h1 = 0.55 * np.linalg.norm(corner - p_in); h2 = 0.55 * np.linalg.norm(p_out - corner)
            c1 = p_in + h1 * u; c2 = p_out - h2 * v
            conn = [(1 - k) ** 3 * p_in + 3 * (1 - k) ** 2 * k * c1 + 3 * (1 - k) * k ** 2 * c2 + k ** 3 * p_out
                    for k in np.linspace(0, 1, 80)]
        ex = [t * v + LO * rv for t in np.arange(H, LEG + 0.01, 1.0)]
        raw = np.array(entry + conn[:-1] + ex)
        seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        keep = np.concatenate([[True], seg > 1e-6]); raw = raw[keep]
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))])
        self.length = cum[-1]
        ss = np.arange(0, self.length, RES)
        self.pts = np.stack([np.interp(ss, cum, raw[:, 0]), np.interp(ss, cum, raw[:, 1])], 1)
        d = np.gradient(self.pts, axis=0)
        self.head = np.arctan2(d[:, 1], d[:, 0])
        self.n = len(ss)
        along_in = -(self.pts @ u)       # distance to center before the box (entry side)
        along_out = self.pts @ v         # distance from center after the box (exit side)
        first = lambda cond: float(np.argmax(cond)) * RES
        self.s_stop = first(along_in <= S_STOP_D)
        self.s_cw_in = first(along_in <= CW_C)
        self.s_box0 = first(along_in <= H)
        self.s_box1 = first((along_out >= H) & (ss > self.s_box0 + 1))
        self.s_cw_out = first((along_out >= CW_C) & (ss > self.s_box0 + 1))
        self.s_goal = self.s_box1 + 30.0
        self.exit_leg = int(np.argmax(LEG_DIR @ v))
        self.conn_pts = np.array(conn)
        # speed limit from curvature, then look-ahead braking envelope -> v0(s)
        dh = np.abs(wrap(np.diff(self.head, append=self.head[-1]))) / RES
        k = np.convolve(dh, np.ones(9) / 9, mode='same')
        vlim = np.minimum(V_CRUISE, np.sqrt(2.2 / np.maximum(k, 1e-4)))
        v0 = vlim.copy()
        for i in range(self.n - 2, -1, -1):  # backward pass: v0[i] <= sqrt(v0[i+1]^2 + 2*b*ds)
            v0[i] = min(v0[i], math.sqrt(v0[i + 1] ** 2 + 2 * 1.5 * RES))
        self.v0 = v0

    def idx(self, s):
        return np.clip(np.asarray(s) / RES, 0, self.n - 1.001)

    def pos(self, s):
        f = self.idx(s); i = np.floor(f).astype(int); w = (f - i)[..., None]
        return self.pts[i] * (1 - w) + self.pts[i + 1] * w

    def heading(self, s):
        return self.head[np.round(self.idx(s)).astype(int)]

    def vmax(self, s):
        return float(self.v0[int(round(float(self.idx(s))))])

    def project(self, xy, s_guess=None):
        if s_guess is None:
            lo, hi = 0, self.n
        else:
            c = int(s_guess / RES); lo, hi = max(0, c - 40), min(self.n, c + 80)
        d = np.linalg.norm(self.pts[lo:hi] - xy, axis=1)
        i = lo + int(np.argmin(d))
        t = self.head[i]
        dx, dy = xy[0] - self.pts[i, 0], xy[1] - self.pts[i, 1]
        lat = -math.sin(t) * dx + math.cos(t) * dy
        lon = math.cos(t) * dx + math.sin(t) * dy
        return i * RES + lon, lat


ROUTES = [Route(a, t) for a in range(4) for t in range(3)]


def in_box(p, m=0.5):
    return abs(p[0]) < H + m and abs(p[1]) < H + m


def idm(v, v0, obs, amax=2.0, b=3.0, T=1.2):
    v0 = max(v0, 0.5)
    a = amax * (1 - (v / v0) ** 4)
    for gap, vo, s0 in obs:
        dv = v - vo
        ss = s0 + max(0.0, v * T + v * dv / (2 * math.sqrt(amax * b)))
        a = min(a, amax * (1 - (v / v0) ** 4 - (ss / max(gap, 0.1)) ** 2))
    return max(-8.0, min(amax, a))


def los_clear(ox, oy, T, B, yaw, hl=CAR_L / 2 - 0.05, hw=CAR_W / 2 - 0.05):
    """For rays from (ox,oy) to each target T (K,2): True if no occluder box (centers B (M,2), headings yaw) cuts the ray."""
    if len(B) == 0:
        return np.ones(len(T), bool)
    c, s_ = np.cos(yaw)[None], np.sin(yaw)[None]
    p0 = np.array([ox, oy])[None, None, :] - B[None]                      # (1,M,2)
    d = (T - np.array([ox, oy]))[:, None, :]                              # (K,1,2)
    p0x = c * p0[..., 0] + s_ * p0[..., 1]; p0y = -s_ * p0[..., 0] + c * p0[..., 1]
    dx = c * d[..., 0] + s_ * d[..., 1]; dy = -s_ * d[..., 0] + c * d[..., 1]
    tmin = np.zeros(dx.shape); tmax = np.ones(dx.shape)
    for p, dd, h in ((p0x, dx, hl), (p0y, dy, hw)):
        p = np.broadcast_to(p, dd.shape)
        par = np.abs(dd) < 1e-9; dds = np.where(par, 1.0, dd)
        t1 = (-h - p) / dds; t2 = (h - p) / dds
        lo = np.where(par, np.where(np.abs(p) <= h, -np.inf, np.inf), np.minimum(t1, t2))
        hi = np.where(par, np.where(np.abs(p) <= h, np.inf, -np.inf), np.maximum(t1, t2))
        tmin = np.maximum(tmin, lo); tmax = np.minimum(tmax, hi)
    return ~(tmin <= tmax).any(axis=1)


def car_circles(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * o, y + s * o] for o in (-1.4, 0.0, 1.4)])


class World:
    """One episode. Ego is driven by waypoints (ego frame) through `control`."""

    def __init__(self, seed, dart=0.0):
        rng = np.random.default_rng(seed)
        self.rng, self.seed, self.dart = rng, seed, dart
        self.t = 0.0; self.step_i = 0
        self.offset = rng.uniform(0, CYCLE)
        self.density = rng.uniform(0.03, 0.09)
        self.ped_rate = rng.uniform(0.02, 0.10)
        a = int(rng.integers(4)); turn = int(rng.integers(3))
        self.route = ROUTES[a * 3 + turn]
        s0 = rng.uniform(15, 45); v0 = rng.uniform(3, 9)
        self.jay = None
        if rng.uniform() < 0.45:
            leg_choice = rng.uniform() < 0.6
            self.jay = dict(entry=bool(leg_choice), trig=rng.uniform(16, 32), speed=rng.uniform(1.1, 1.6), done=False)
        self.cars = []; self.next_id = 1; self.peds = []
        for ap in range(4):
            s = rng.uniform(0, 15)
            while s < 70:
                self._add_car(ap, s, rng.uniform(5, 9))
                s += rng.uniform(14, 40)
        self.ego = None
        for _ in range(40):  # warmup without ego
            self._step_world()
        # insert ego, clear its neighbourhood on the entry leg
        p = self.route.pos(s0)
        self.cars = [c for c in self.cars if not (np.linalg.norm(c['p'] - p) < 14 and abs(wrap(c['yaw'] - APPROACH_HEAD[a])) < 0.5)
                     and np.linalg.norm(c['p'] - p) > 4]
        self.ego = dict(x=p[0], y=p[1], yaw=float(self.route.heading(s0)), v=v0, steer=0.0, s=s0)
        self.ego_s_start = s0
        self.dart_steer = 0.0
        self.ev = dict(collision_car=0, collision_ped=0, red=0, off_route=0, completed=0)
        self.events = []; self.done = False; self.speed_sum = 0.0; self.saw_red = False
        self.min_ped_dist = 99.0
        self.trk_c, self.trk_p = {}, {}
        self.perceive()

    # ---------------- agents ----------------
    def _add_car(self, ap, s, v, tu=None, vd=None):
        if tu is None:
            tu, vd = self.rng.uniform(), self.rng.uniform(8, 11)
        turn = 0 if tu < 0.2 else (1 if tu < 0.75 else 2)
        r = ROUTES[ap * 3 + turn]
        p = r.pos(s)
        self.cars.append(dict(id=self.next_id, r=r, s=s, v=v, vd=vd, p=p, yaw=float(r.heading(s))))
        self.next_id += 1

    def lights(self):
        return [light_state(a, self.t, self.offset) for a in range(4)]

    def route_color(self, r, lights):
        return lights[r.a][1 if r.turn == 0 else 0]

    def ego_pose(self):
        e = self.ego
        return e['x'], e['y'], e['yaw'], e['v']

    def entities(self, exclude_id):
        if exclude_id == 0 and PERCEPTION:   # the ego only knows what it perceives
            return [(c['p'][0], c['p'][1], c['yaw'], c['v'], c['id']) for c in self.perc_cars]
        out = []
        for c in self.cars:
            if c['id'] != exclude_id:
                out.append((c['p'][0], c['p'][1], c['yaw'], c['v'], c['id']))
        if self.ego is not None and exclude_id != 0:
            e = self.ego
            out.append((e['x'], e['y'], e['yaw'], e['v'], 0))
        return out

    def obstacles(self, r, s, v, me_id, lights):
        """Obstacles along route r ahead of a car at center arc-length s: list of (gap, speed_along, s0)."""
        obs = []
        ss = s + np.arange(0, 40.01, 1.0)
        P = r.pos(ss); T = r.heading(ss)
        ents = self.entities(me_id)
        if ents:
            E = np.array([[e[0], e[1]] for e in ents])
            D = np.linalg.norm(P[:, None, :] - E[None, :, :], axis=2)
            ks = np.argmin(D, axis=0)
            for m, e in enumerate(ents):
                k = ks[m]; d = D[k, m]
                thr = 3.0 if (e[4] == 0 and me_id != 0 and in_box(E[m], 3.0)) else 2.0
                if d > thr or k == 0 and d > 1.0:
                    continue
                along = ss[k] - s
                diff = wrap(e[2] - T[k])
                if abs(diff) < 1.05:
                    obs.append((along - CAR_L, e[3] * math.cos(diff), 2.0))
                elif along < 20 and (in_box(E[m]) or in_box(P[k])):
                    if np.linalg.norm(E[m] - P[k]) < along or e[4] == 0 and me_id != 0:
                        obs.append((along - CAR_L / 2 - 2.5, 0.0, 1.0))
        peds = self.perc_peds if (me_id == 0 and PERCEPTION) else self.peds
        if peds:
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
        if front < r.s_stop + 1.0:   # same threshold as the red-light violation check
            col = self.route_color(r, lights); dist = r.s_stop - front
            stop = col == RED or (col == YELLOW and v * v / (2 * 3.0) <= dist + 0.5)
            if not stop and r.turn == 0 and self._oncoming_busy(r, me_id, lights[(r.a + 2) % 4][0]):
                stop = True
            if stop:
                obs.append((max(dist, 0.05), 0.0, 0.5))
        return obs

    def _oncoming_busy(self, r, me_id, col):
        opp = (r.a + 2) % 4
        if me_id == 0 and PERCEPTION:
            others = self.perc_cars
        else:
            others = self.cars + ([dict(id=0, r=self.route, s=self.ego['s'], v=self.ego['v'])] if self.ego is not None else [])
        for c in others:
            if c['id'] == me_id or c['r'].a != opp or c['r'].turn == 0:
                continue
            q, s, v = c['r'], c['s'], c['v']
            if q.s_box0 - 2 < s < q.s_box0 + (q.s_box1 - q.s_box0) * 0.8:
                return True
            if q.s_stop - 60 < s <= q.s_box0 - 2:
                d = q.s_stop - (s + CAR_L / 2)
                if d > 0 and (col == RED or (col == YELLOW and v * v / 6.0 <= d + 0.5)):
                    continue  # will stop for its light
                if (q.s_box0 - s) / max(v, 0.5) < 7.5:
                    return True
        return False

    def perceive(self):
        """Ego perception: range PERC_RANGE, line of sight not blocked by other cars' boxes (rays to the center and the
        two outermost corners; peds: center and +-0.3 m), plus a MEMORY_S constant-velocity track memory.
        Fills self.perc_cars / self.perc_peds (vis=1 seen now, vis=2 remembered). Traffic lights are always known.
        Turn intent (route) and arc position of seen cars are treated as observable (turn signals / lane)."""
        e = self.ego; ex, ey, t = e['x'], e['y'], self.t
        cars = self.cars
        C = np.array([[c['p'][0], c['p'][1], c['yaw']] for c in cars]) if cars else np.zeros((0, 3))
        if len(C):
            dist = np.hypot(C[:, 0] - ex, C[:, 1] - ey)
            cs, sn = np.cos(C[:, 2]), np.sin(C[:, 2])
            fw = np.stack([cs, sn], 1); lf = np.stack([-sn, cs], 1)
            hl, hw = CAR_L / 2, CAR_W / 2
            corners = np.stack([C[:, :2] + a * hl * fw + b * hw * lf for a in (1, -1) for b in (1, -1)], 1)   # (N,4,2)
            for i in np.where(dist < PERC_RANGE)[0]:
                ac = math.atan2(C[i, 1] - ey, C[i, 0] - ex)
                rel = wrap(np.arctan2(corners[i, :, 1] - ey, corners[i, :, 0] - ex) - ac)
                T = np.stack([C[i, :2], corners[i, int(np.argmin(rel))], corners[i, int(np.argmax(rel))]])
                occ = [j for j in range(len(C)) if j != i and dist[j] < dist[i] + 3]
                if los_clear(ex, ey, T, C[occ, :2], C[occ, 2]).any():
                    c = cars[i]
                    self.trk_c[c['id']] = dict(id=c['id'], p=c['p'].copy(), yaw=c['yaw'], v=c['v'], r=c['r'], s=c['s'], t=t)
        for pd in self.peds:
            dp = math.hypot(pd['p'][0] - ex, pd['p'][1] - ey)
            if dp >= PERC_RANGE:
                continue
            ray = np.array([pd['p'][0] - ex, pd['p'][1] - ey]) / max(dp, 1e-6); n = np.array([-ray[1], ray[0]])
            T = np.stack([pd['p'], pd['p'] + 0.3 * n, pd['p'] - 0.3 * n])
            occ = [j for j in range(len(C)) if math.hypot(C[j, 0] - ex, C[j, 1] - ey) < dp + 3]
            if los_clear(ex, ey, T, C[occ, :2], C[occ, 2]).any():
                self.trk_p[pd['id']] = dict(id=pd['id'], p=pd['p'].copy(), vel=pd['vel'].copy(), t=t)
        self.trk_c = {k: v for k, v in self.trk_c.items() if t - v['t'] <= MEMORY_S + 1e-6}
        self.trk_p = {k: v for k, v in self.trk_p.items() if t - v['t'] <= MEMORY_S + 1e-6}
        self.perc_cars = []
        for v in self.trk_c.values():
            dt = t - v['t']
            p = v['p'] + v['v'] * dt * np.array([math.cos(v['yaw']), math.sin(v['yaw'])])
            self.perc_cars.append(dict(id=v['id'], p=p, yaw=v['yaw'], v=v['v'], r=v['r'], s=v['s'] + v['v'] * dt, vis=1 if dt < 1e-6 else 2))
        self.perc_peds = [dict(id=v['id'], p=v['p'] + v['vel'] * (t - v['t']), vel=v['vel'], vis=1 if t - v['t'] < 1e-6 else 2)
                          for v in self.trk_p.values()]

    def _step_world(self):
        lights = self.lights()
        acc = []
        for c in self.cars:
            obs = self.obstacles(c['r'], c['s'], c['v'], c['id'], lights)
            acc.append(idm(c['v'], min(c['vd'], c['r'].vmax(c['s'])), obs))
        for c, a in zip(self.cars, acc):
            c['v'] = max(0.0, c['v'] + a * DT); c['s'] += c['v'] * DT
            c['p'] = c['r'].pos(c['s']); c['yaw'] = float(c['r'].heading(c['s']))
        self.cars = [c for c in self.cars if c['s'] < c['r'].length - 1]
        ents = self.entities(-1)
        for pd in self.peds:  # pedestrians pause if a car body is right in front of them
            nxt = pd['p'] + pd['vel'] * 1.0
            blocked = any(np.min(np.linalg.norm(car_circles(e[0], e[1], e[2]) - nxt, axis=1)) < 1.5 for e in ents
                          if abs(e[0] - nxt[0]) < 6 and abs(e[1] - nxt[1]) < 6)
            if not blocked:
                pd['p'] = pd['p'] + pd['vel'] * DT; pd['left'] -= np.linalg.norm(pd['vel']) * DT
        self.peds = [p for p in self.peds if p['left'] > 0]
        # spawns: fixed number of random draws per step so streams stay aligned across drivers
        u = self.rng.uniform(size=4); vs = self.rng.uniform(5, 9, size=4)
        tus = self.rng.uniform(size=4); vds = self.rng.uniform(8, 11, size=4)
        for ap in range(4):
            if u[ap] < self.density * DT:
                sp = ROUTES[ap * 3 + 1].pos(0.0)
                if all(math.hypot(e[0] - sp[0], e[1] - sp[1]) > 15 for e in self.entities(-1)):
                    self._add_car(ap, 0.0, vs[ap], tus[ap], vds[ap])
        pu = self.rng.uniform(size=4); pdir = self.rng.uniform(size=4); psp = self.rng.uniform(1.1, 1.6, size=4)
        for k in range(4):
            if pu[k] < self.ped_rate * DT and walk_ok(k, self.t, self.offset):
                self._add_ped(k, 1.0 if pdir[k] < 0.5 else -1.0, psp[k])
        self.t += DT

    def _add_ped(self, k, sgn, speed):
        w = LEG_DIR[k]; p = np.array([w[1], -w[0]])
        c = CW_C * w
        start = c - sgn * CW_HALF_LEN * p
        self.next_pid = getattr(self, 'next_pid', 0) + 1
        self.peds.append(dict(id=self.next_pid, p=start, vel=sgn * p * speed, left=2 * CW_HALF_LEN))

    # ---------------- ego ----------------
    def control(self, wps):
        """Shared low-level controller: pure pursuit on waypoint polyline + speed from first waypoints."""
        e = self.ego; v = e['v']
        pts = np.vstack([[0.0, 0.0], wps])
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        if cum[-1] > 1.0:
            ld = min(max(3.0, 0.9 * v), cum[-1])
            tx = np.interp(ld, cum, pts[:, 0]); ty = np.interp(ld, cum, pts[:, 1])
            dist = math.hypot(tx, ty)
            steer = math.atan2(2 * WHEELBASE * ty / max(dist ** 2, 1e-3), 1.0)
        else:
            steer = e.get('steer_cmd', 0.0)   # hold last clean command when the plan is (almost) stationary
        e['steer_cmd'] = steer
        a0 = 2 * (cum[1] - v * 0.5) / 0.25
        a1 = 2 * (cum[2] - v * 1.0) / 1.0
        acc = float(np.clip(0.5 * (a0 + a1), -6.0, 3.0))
        if DEADZONE and cum[-1] < DEADZONE:   # plan says (almost) stay: hold the brake instead of creeping
            acc = min(acc, -3.0)
        return float(np.clip(steer, -0.6, 0.6)), acc

    def step(self, wps):
        """Advance one tick with ego following `wps` (8x2 ego frame). Returns done."""
        steer, acc = self.control(wps)
        e = self.ego
        nz = self.rng.normal(size=3); ku = self.rng.uniform()
        if self.dart > 0:
            # DAgger-lite state perturbation (data collection only): small steering drift + rare lateral/yaw kicks.
            # No speed noise (it caused rear-end crashes). Labels stay the expert's clean plan from the visited state.
            self.dart_steer = 0.9 * self.dart_steer + 0.012 * min(self.dart, 1.5) * nz[0]
            steer += self.dart_steer
            if ku < 0.01 * self.dart and e['v'] > 1.0:
                lim = 0.6 if self.dart <= 1.0 else 1.0
                c, s_ = math.cos(e['yaw']), math.sin(e['yaw']); off = float(np.clip(0.35 * math.sqrt(max(self.dart, 1.0)) * nz[1], -lim, lim))
                e['x'] -= s_ * off; e['y'] += c * off; e['yaw'] = float(wrap(e['yaw'] + float(np.clip(0.05 * nz[2], -0.1, 0.1))))
        lights = self.lights()
        e['steer'] = steer
        e['x'] += e['v'] * math.cos(e['yaw']) * DT; e['y'] += e['v'] * math.sin(e['yaw']) * DT
        e['yaw'] = float(wrap(e['yaw'] + e['v'] / WHEELBASE * math.tan(steer) * DT))
        e['v'] = max(0.0, min(15.0, e['v'] + acc * DT))
        s_prev = e['s']
        e['s'], lat = self.route.project(np.array([e['x'], e['y']]), e['s'])
        r = self.route
        # red light: front crosses stop line + 1m while red
        f0, f1 = s_prev + CAR_L / 2, e['s'] + CAR_L / 2
        col = self.route_color(r, lights)
        if f0 < r.s_stop + 1.0 <= f1 and col == RED:
            self.ev['red'] += 1; self.events.append(dict(t=self.step_i, type='red'))
        if f1 < r.s_stop + 0.5 and col == RED:
            self.saw_red = True
        # jaywalker trigger
        if self.jay is not None and not self.jay['done']:
            s_cw = r.s_cw_in if self.jay['entry'] else r.s_cw_out
            if s_cw - e['s'] < self.jay['trig']:
                k = r.a if self.jay['entry'] else r.exit_leg
                w = LEG_DIR[k]; p = np.array([w[1], -w[0]]); lp = r.pos(s_cw)
                sgn = -1.0 if np.dot(lp - CW_C * w, p) > 0 else 1.0
                self._add_ped(k, sgn, self.jay['speed']); self.jay['done'] = True
        self._step_world()
        self.step_i += 1
        self.perceive()
        self.speed_sum += e['v']
        # collisions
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
        if self.step_i >= MAX_STEPS:
            self.done = True
        return self.done

    def progress(self):
        r = self.route
        return float(np.clip((self.ego['s'] - self.ego_s_start) / (r.s_goal - self.ego_s_start), 0, 1))

    def metrics(self):
        m = dict(self.ev)
        m['progress'] = self.progress(); m['steps'] = self.step_i
        m['avg_speed'] = self.speed_sum / max(1, self.step_i)
        m['timeout'] = int(not self.ev['completed'] and not self.ev['collision_car'] and not self.ev['collision_ped'] and not self.ev['off_route'])
        return m


# ---------------- expert ----------------
def expert_plan(w):
    """Roll IDM forward 4 s along the route centerline; return 8 waypoints in ego frame (0.5 s spacing)."""
    e = w.ego; r = w.route
    s, v = e['s'], e['v']
    obs = w.obstacles(r, s, v, 0, w.lights())
    s0_ = s; out = []
    for i in range(1, 41):
        cur = [(g + vo * (i - 1) * DT - (s - s0_), vo, z) for g, vo, z in obs]
        a = idm(v, r.vmax(s), cur, b=3.0)
        v = max(0.0, v + a * DT); s += v * DT
        if i % 5 == 0:
            out.append(s)
    P = r.pos(np.array(out))
    return to_ego(P, e['x'], e['y'], e['yaw'])


def to_ego(P, x, y, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    d = P - np.array([x, y])
    return np.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1]], 1)


def to_world(Q, x, y, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * Q[:, 0] - s_ * Q[:, 1], y + s_ * Q[:, 0] + c * Q[:, 1]], 1)


# ---------------- observation (world frame raw, converted to tokens in model.py) ----------------
MAX_CARS, MAX_PEDS = 16, 8


def observe(w, car_r=60.0, max_cars=MAX_CARS, ped_r=50.0, max_peds=MAX_PEDS, perceived=False):
    """Object list for the student. r1/r2: cars 16 within 60 m, peds 8 within 50 m. r3: cars 24 within 90 m, peds 8 within 60 m."""
    e = w.ego; xy = np.array([e['x'], e['y']])
    cars = np.zeros((max_cars, 4), np.float32); cm = np.zeros(max_cars, np.float32)
    cars_src = w.perc_cars if perceived else w.cars
    peds_src = w.perc_peds if perceived else w.peds
    if cars_src:
        C = np.array([[c['p'][0], c['p'][1], c['yaw'], c['v']] for c in cars_src])
        d = np.linalg.norm(C[:, :2] - xy, axis=1); o = np.argsort(d)
        o = [i for i in o if d[i] < car_r][:max_cars]
        cars[:len(o)] = C[o]; cm[:len(o)] = 1
    peds = np.zeros((max_peds, 4), np.float32); pm = np.zeros(max_peds, np.float32)
    if peds_src:
        Pd = np.array([[p['p'][0], p['p'][1], p['vel'][0], p['vel'][1]] for p in peds_src])
        d = np.linalg.norm(Pd[:, :2] - xy, axis=1); o = [i for i in np.argsort(d) if d[i] < ped_r][:max_peds]
        peds[:len(o)] = Pd[o]; pm[:len(o)] = 1
    return dict(ego=np.array([e['x'], e['y'], e['yaw'], e['v']], np.float32), route=np.int64(w.route.id),
                cars=cars, car_m=cm, peds=peds, ped_m=pm, lights=np.array(w.lights(), np.int64))


# ---------------- static map for tokens & viewer ----------------
def lane_chunks():
    """Lane centerline chunks (10 points each) for future student tokens.
    type 0 inbound (through lane / left route incl. pocket), 1 connector, 2 outbound. Returns pts (C,10,2), type (C,), route mask (12,C)."""
    pts, typ, owner = [], [], []
    for a in range(4):
        for turn in (1, 0):   # through lane, then the left route's taper+pocket part
            r = ROUTES[a * 3 + turn]
            k_lo = 0 if turn == 1 else r.s_box0 - (POCKET + TAPER + 2)
            ks = np.arange(k_lo, r.s_box0, 20.0).tolist() + [r.s_box0]
            for k0, k1 in zip(ks[:-1], ks[1:]):
                pts.append(r.pos(np.linspace(k0, k1, 10))); typ.append(0); owner.append(('in', a, turn))
    for k in range(4):  # outbound leg k (straight route from approach (k+2)%4)
        r = ROUTES[((k + 2) % 4) * 3 + 1]
        for k0 in range(0, 73, 20):
            a0 = r.s_box1 + k0; a1 = r.s_box1 + min(k0 + 20, 73)
            pts.append(r.pos(np.linspace(a0, a1, 10))); typ.append(2); owner.append(('out', k, 0))
    for r in ROUTES:
        pts.append(r.pos(np.linspace(r.s_box0, r.s_box1, 10))); typ.append(1); owner.append(('conn', r.id, 0))
    mask = np.zeros((12, len(pts)), np.float32)
    for r in ROUTES:
        for j, (kind, key, sub) in enumerate(owner):
            if (kind == 'in' and key == r.a and (sub == 1 or r.turn == 0)) or (kind == 'out' and key == r.exit_leg)                     or (kind == 'conn' and key == r.id):
                mask[r.id, j] = 1
    return np.array(pts, np.float32), np.array(typ, np.int64), mask


def light_tokens_static():
    pos, head = [], []
    for a in range(4):
        r = ROUTES[a * 3 + 1]
        pos.append(r.pos(r.s_stop)); head.append(APPROACH_HEAD[a])
    return np.array(pos, np.float32), np.array(head, np.float32)


def static_map():
    """Geometry for the viewer. Per leg frame: u = inbound travel dir, r = its right; point(d, o) = -d*u + o*r."""
    legs = []
    for a in range(4):
        th = APPROACH_HEAD[a]
        u = np.array([math.cos(th), math.sin(th)]); r = np.array([math.sin(th), -math.cos(th)])
        legs.append(dict(u=u.round(4).tolist(), r=r.round(4).tolist()))
    cws = []
    for k in range(4):
        w = LEG_DIR[k]; p = np.array([w[1], -w[0]]); c = CW_C * w
        cws.append(dict(c=c.round(2).tolist(), along=p.round(3).tolist(), w=3.0, len=2 * CW_HALF_LEN))
    return dict(H=H, leg=LEG, lane_w=LANE_W, lo=LO, road_half=ROAD_HALF, pocket=POCKET, taper=TAPER,
                stop_d=S_STOP_D, cw=[CW_C - 1.5, CW_C + 1.5], legs=legs,
                routes={r.id: r.pts[::8].round(2).tolist() for r in ROUTES}, crosswalks=cws)
