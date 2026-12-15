"""Special-situation scenarios (drive_sim_x). sim.py / maps.py are NOT modified: everything new lives here.

Scenario families (each: procedural training builder with seeded params + a held-out variant whose params are excluded
from the training ranges):
  rot  회전교차로   multi-lane roundabout, 4-6 legs, 2 circulating lanes, yield on entry, lane choice before entry
                    (inner = left/U, outer = right/straight), inner->outer change before the exit
  uns  무신호 교차로 all-way stop (first come first go) or two-way stop (minor road stop + gap acceptance with corner
                    buildings -> creep to peek), unprotected left on the major road
  obs  장애물 회피   parked / double-parked / broken-down car / cone work zone in the ego lane -> borrow the oncoming lane
                    when it is visibly clear, else wait
  clo  도로 통제     road closed (barrier): seen before the junction -> reroute; seen after the turn -> turn around
                    (U-turn or multi-point turn with REVERSE) and reroute through the junction
  aly  골목         narrow alley with blind side openings: pedestrian / car emerging; visibility-limited speed
  sch  어린이 보호구역 30 km/h zone, parked-car row, child darting out between parked cars

Common machinery: arbitrary polyline paths (Path), geometric conflict detection between paths (crossing / merging /
head-on), per-path priority zones (yield/stop lines, first-come-first-go, gap acceptance), static objects (block and/or
occlude), ego perception with static occluders (90 m, line of sight, 1 s track memory; statics remembered once seen),
signed-speed controller (waypoints behind the car = reverse gear).
The expert only uses: perceived cars/peds/statics, the map geometry (lanes, signs, building outlines) and its route.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
import sim
from sim import DT, CAR_L, CAR_W, RES, WHEELBASE, idm, wrap, car_circles, los_clear, to_ego, to_world

HL, HW = CAR_L / 2, CAR_W / 2
OBJ_KINDS = ['cone', 'barrier', 'car', 'stop', 'yield', 'limit', 'wall']
OBJ_KIND_OF = dict(cone=0, barrier=1, car=2, stop=3, yield_=4, limit=5, wall=6, curb=6, school=5)
OWN_NONE = 3          # 'own light' class for "no traffic signal" (new 4th class)
CMD_UTURN = 3         # nav command class for "turn around" (new 4th class)
SCEN_KO = dict(rot='회전교차로', uns='무신호 교차로', obs='장애물 회피', clo='도로 통제', aly='골목', sch='어린이 보호구역')


# ======================================================================= geometry helpers
def unit(a):
    return np.array([math.cos(a), math.sin(a)])


def lnorm(a):
    return np.array([-math.sin(a), math.cos(a)])


def seg(p0, p1, step=0.5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
    return p0 + (p1 - p0) * np.linspace(0, 1, n)[:, None]


def arc(c, R, a0, a1, step=0.5):
    n = max(2, int(math.ceil(abs(a1 - a0) * R / step)) + 1)
    a = np.linspace(a0, a1, n)
    return np.asarray(c, float) + R * np.stack([np.cos(a), np.sin(a)], 1)


def bez(p0, d0, p1, d1, n=60):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d0 = np.asarray(d0, float) / np.linalg.norm(d0); d1 = np.asarray(d1, float) / np.linalg.norm(d1)
    ch = float(np.linalg.norm(p1 - p0))
    A = np.array([[d0[0], d1[0]], [d0[1], d1[1]]])
    if abs(np.linalg.det(A)) < 0.05:
        h1 = h2 = 0.4 * ch
    else:
        ab = np.linalg.solve(A, p1 - p0)
        if ab[0] <= 0 or ab[1] <= 0:
            h1 = h2 = 0.4 * ch
        else:
            h1, h2 = min(0.55 * ab[0], ch), min(0.55 * ab[1], ch)
    c1 = p0 + h1 * d0; c2 = p1 - h2 * d1
    q = np.linspace(0, 1, n)[:, None]
    return (1 - q) ** 3 * p0 + 3 * (1 - q) ** 2 * q * c1 + 3 * (1 - q) * q ** 2 * c2 + q ** 3 * p1


def heads(pts):
    d = np.gradient(pts, axis=0)
    return np.arctan2(d[:, 1], d[:, 0])


def cumlen(pts):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def offset_line(pts, off):
    """Shift a polyline sideways; off scalar or per-point array, + = left of travel."""
    h = heads(pts); n = np.stack([-np.sin(h), np.cos(h)], 1)
    return pts + np.reshape(np.asarray(off, float), (-1, 1)) * n


def sstep(x):
    x = np.clip(x, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def resample(raw, step):
    raw = np.asarray(raw, float)
    sg = np.linalg.norm(np.diff(raw, axis=0), axis=1); raw = raw[np.concatenate([[True], sg > 1e-6])]
    cum = cumlen(raw); ss = np.arange(0, cum[-1] + 1e-9, step)
    return np.stack([np.interp(ss, cum, raw[:, 0]), np.interp(ss, cum, raw[:, 1])], 1)


class Builder:
    """Concatenate polyline pieces, remembering arc-length marks (same lengths as the final Path)."""

    def __init__(self):
        self.P = np.zeros((0, 2)); self.marks = {}

    def add(self, pts, mark=None):
        pts = np.asarray(pts, float)
        if len(self.P) and np.linalg.norm(self.P[-1] - pts[0]) < 1e-6:
            pts = pts[1:]
        if mark:
            self.mark(mark)
        self.P = np.vstack([self.P, pts]); return self

    def length(self):
        return float(cumlen(self.P)[-1]) if len(self.P) > 1 else 0.0

    def mark(self, name):
        self.marks[name] = self.length()

    def s_of(self, xy):
        """Arc length of the polyline point nearest to xy."""
        c = cumlen(self.P); i = int(np.argmin(np.linalg.norm(self.P - np.asarray(xy), axis=1))); return float(c[i])


def rect_dist(P, cx, cy, yaw, hl, hw):
    """Distance from points P (...,2) to oriented rectangles (broadcast over leading dims)."""
    rx, ry = P[..., 0] - cx, P[..., 1] - cy
    c, s_ = np.cos(yaw), np.sin(yaw)
    lx = rx * c + ry * s_; ly = -rx * s_ + ry * c
    return np.hypot(np.maximum(np.abs(lx) - hl, 0), np.maximum(np.abs(ly) - hw, 0))


# ======================================================================= paths, conflicts
class Path(sim.Route):
    """Arbitrary polyline route (forward driving). zones: priority/yield zones:
    dict(key, s0, s1, prio (0 yield, 1 unprotected left, 2 priority), line (front position to stop at), stop (stop sign),
         peek / deep (front positions to creep to for a view), fcfs (first come first go), gap ('clear' | 'enter'))."""

    def __init__(self, raw, pid, vmax=10.0, limits=(), zones=(), turn=1, marks=None, name='', goal=None, lane=None):
        raw = np.asarray(raw, float)
        sg = np.linalg.norm(np.diff(raw, axis=0), axis=1); raw = raw[np.concatenate([[True], sg > 1e-6])]
        cum = cumlen(raw); self.length = float(cum[-1])
        ss = np.arange(0, self.length, RES)
        self.pts = np.stack([np.interp(ss, cum, raw[:, 0]), np.interp(ss, cum, raw[:, 1])], 1)
        self.head = heads(self.pts); self.n = len(ss)
        self.id, self.name, self.turn, self.marks, self.lane = pid, name, turn, dict(marks or {}), lane
        dh = np.abs(wrap(np.diff(self.head, append=self.head[-1]))) / RES
        k = np.convolve(dh, np.ones(9) / 9, mode='same')
        vl = np.minimum(vmax, np.sqrt(2.2 / np.maximum(k, 1e-4)))
        self.limits = [tuple(x) for x in limits]
        for s0, s1, v in self.limits:
            i0, i1 = int(max(0, s0) / RES), int(max(0, s1) / RES) + 1
            vl[i0:i1] = np.minimum(vl[i0:i1], v)
        v0 = vl.copy()
        for i in range(self.n - 2, -1, -1):
            v0[i] = min(v0[i], math.sqrt(v0[i + 1] ** 2 + 2 * 1.5 * RES))
        self.v0 = v0
        self.zones = sorted([dict(z) for z in zones], key=lambda z: z['line'])
        for z in self.zones:
            z.setdefault('commit', z.get('deep', z.get('peek', z['line'])))
            z.setdefault('key', f'{pid}:{z["line"]:.1f}')
        self.s_goal = goal if goal is not None else self.length - 8.0
        self.crossings = []

    def prio_at(self, s):
        for z in self.zones:
            if z['s0'] - 1e-6 <= s <= z['s1']:
                return z['prio']
        return 2

    def zone_at(self, s):
        for z in self.zones:
            if z['s0'] - 1e-6 <= s <= z['s1']:
                return z
        return None

    def limit_at(self, s):
        v = 99.0
        for s0, s1, lim in self.limits:
            if s0 <= s <= s1:
                v = min(v, lim)
        return v


def find_conflicts(A, B, thr=2.4):
    """Where two paths come closer than thr: 'cross' (crossing / head-on, whole overlap) or 'merge' (joining the same
    lane: only the merge point). Shared starts (same lane origin, diverging later) are ignored (car following)."""
    lo = np.maximum(A.pts.min(0), B.pts.min(0)) - thr; hi = np.minimum(A.pts.max(0), B.pts.max(0)) + thr
    if np.any(lo > hi):
        return []
    ia = np.arange(0, A.n, 4); ib = np.arange(0, B.n, 4)
    d, j = cKDTree(B.pts[ib]).query(A.pts[ia], distance_upper_bound=thr)
    m = np.isfinite(d); out = []; k = 0; N = len(ia)
    while k < N:
        if not m[k]:
            k += 1; continue
        k0 = k
        while k < N and m[k]:
            k += 1
        k1 = k - 1
        jb = ib[j[k0:k1 + 1]]
        sa0, sa1 = ia[k0] * RES, ia[k1] * RES; sb_start = jb[0] * RES
        if sa0 < 2.0 or sb_start < 2.0:
            continue
        hd_end = abs(wrap(A.head[ia[k1]] - B.head[jb[-1]]))
        if hd_end < 0.5 and (sa1 - sa0) > 12:
            out.append(dict(kind='merge', a0=sa0, a1=sa0 + 4.0, b0=sb_start, b1=sb_start + 4.0))
        else:
            out.append(dict(kind='cross', a0=sa0, a1=sa1, b0=float(jb.min() * RES), b1=float(jb.max() * RES)))
    return out


class SMap:
    """One scenario instance (geometry + scripted events + ego task). Built by the family builders below."""

    def __init__(self, name, fam, label, paths, lanes, statics, spawns, ego, draw, crosswalks=(), blind=(), triggers=(),
                 max_steps=700, warmup=60, density=(0.04, 0.09), ped_rate=(0.0, 0.0), params=None, held=False, tags=(),
                 rude=0.0):
        self.name, self.fam, self.label = name, fam, label
        self.paths, self.lanes, self.statics, self.spawns, self.ego, self.draw = paths, lanes, statics, spawns, ego, draw
        self.crosswalks, self.blind, self.triggers = list(crosswalks), list(blind), list(triggers)
        self.max_steps, self.warmup, self.density, self.ped_rate = max_steps, warmup, density, ped_rate
        self.params, self.held, self.tags, self.rude = params or {}, held, list(tags), rude
        self._conf = {}

    def conf(self, A, B):
        k = (A.id, B.id)
        if k not in self._conf:
            self._conf[k] = find_conflicts(A, B) if A is not B else []
        return self._conf[k]


def S(kind, p, yaw=0.0, L=0.5, W=0.5, block=True, occl=False, val=0.0, h=1.0, **kw):
    """Static object."""
    return dict(kind=kind, p=np.asarray(p, float), yaw=float(yaw), L=float(L), W=float(W), block=block, occl=occl,
                val=float(val), h=float(h), **kw)


# ======================================================================= world
class SWorld:
    """Episode in a scenario map. Ego follows waypoints through `control` (signed speed: reverse when the plan is behind)."""

    def __init__(self, mp, seed, dart=0.0):
        rng = np.random.default_rng(seed * 7 + 99)
        self.mp, self.seed, self.rng, self.dart = mp, seed, rng, dart
        self.t = 0.0; self.step_i = 0; self.offset = 0.0
        self.statics = [dict(o) for o in mp.statics]
        self.cars, self.peds = [], []; self.next_id = 1; self.next_pid = 0
        self.density = rng.uniform(*mp.density); self.ped_rate = rng.uniform(*mp.ped_rate)
        self.stop_t, self.stopped_ok, self.t_arr, self.stuck = {}, set(), {}, {}
        self._still = {}
        self.trig_done = [False] * len(mp.triggers)
        self.route = mp.paths[mp.ego['route']]; self.route0 = self.route
        self.mode = 'drive'; self.turn_pending = False; self.rerouted = None; self.switched = False
        self.perc_obj = set(); self.trk_c, self.trk_p = {}, {}; self.perc_cars, self.perc_peds = [], []
        self.ego = None
        for sp in mp.spawns:
            s = rng.uniform(0, 12)
            while s < sp.get('fill', 50):
                self._spawn(sp, s, rng.uniform(4, 8)); s += rng.uniform(14, 35)
        for _ in range(mp.warmup):
            self._step_world()
        s0, v0 = mp.ego['s0'], mp.ego['v0']; p = self.route.pos(s0); h0 = float(self.route.heading(s0))
        self.cars = [c for c in self.cars if np.linalg.norm(c['p'] - p) > 16 or (abs(wrap(c['yaw'] - h0)) > 0.5 and np.linalg.norm(c['p'] - p) > 6)]
        self.ego = dict(x=p[0], y=p[1], yaw=h0, v=v0, steer=0.0, s=s0, steer_cmd=0.0)
        self.ego_s_start = s0; self.dart_steer = 0.0
        self.ev = dict(collision_car=0, collision_ped=0, collision_obj=0, red=0, off_route=0, completed=0, coll_fault=0,
                       coll_unavoid=0, stop_viol=0, speeding=0.0, reverse_m=0.0)
        self.events = []; self.done = False; self.speed_sum = 0.0; self.saw_red = False; self.min_ped_dist = 99.0
        self.hist = []; self.near = set(); self.notes = []
        self._xm = None   # expert maneuver memory (turn-around)
        self.perceive()

    # ------------------------------------------------------------------ agents
    def _spawn(self, sp, s, v, u=None):
        u = self.rng.uniform() if u is None else u
        w = np.cumsum(sp['w']); pid = sp['routes'][int(np.searchsorted(w / w[-1], u))]
        r = self.mp.paths[pid]
        rude = self.rng.uniform() < self.mp.rude
        c = dict(id=self.next_id, r=r, s=s, v=v, vd=self.rng.uniform(7.5, 10.5) * getattr(self.mp, 'vd_scale', 1.0), p=r.pos(s), yaw=float(r.heading(s)),
                 pers='rude' if rude else 'normal', L=CAR_L, W=CAR_W, viol_t=None)
        self.cars.append(c); self.next_id += 1
        return c

    def lights(self):
        return []

    def _ents(self, me_id):
        """Other road users as seen by me: ego -> perceived cars; NPC -> ground truth incl. the ego."""
        if me_id == 0:
            return [(c['p'][0], c['p'][1], c['yaw'], c['v'], c['id']) for c in self.perc_cars]
        out = [(c['p'][0], c['p'][1], c['yaw'], c['v'], c['id']) for c in self.cars if c['id'] != me_id]
        if self.ego is not None:
            e = self.ego; out.append((e['x'], e['y'], e['yaw'], e['v'], 0))
        return out

    def _others(self, me_id):
        if me_id == 0:
            return self.perc_cars
        out = [c for c in self.cars if c['id'] != me_id]
        if self.ego is not None and self.mode == 'drive':
            e = self.ego; out = out + [dict(id=0, r=self.route, s=e['s'], v=max(e['v'], 0.0), p=np.array([e['x'], e['y']]), yaw=e['yaw'])]
        return out

    def _statics_for(self, me_id):
        if me_id == 0:
            return [self.statics[i] for i in sorted(self.perc_obj)]
        return self.statics

    # ------------------------------------------------------------------ obstacles (IDM inputs) along a path
    def obstacles_s(self, r, s, v, me_id, rude=False):
        """Returns (obs list of (gap, v_lead, s0), speed cap)."""
        obs = []; cap = 99.0
        ss = s + np.arange(0, 40.01, 1.0); P = r.pos(ss); T = r.heading(ss)
        ents = self._ents(me_id)
        if ents:
            E = np.array(ents, float)
            E = E[np.hypot(E[:, 0] - P[0, 0], E[:, 1] - P[0, 1]) < 48]
            if len(E):
                D = rect_dist(P[None], E[:, 0, None], E[:, 1, None], E[:, 2, None], HL, HW)    # (n,K)
                hit = D < HW + 0.35
                jam = EXPERT_FIX_E1_UNJAM and me_id > 0 and self._still.get(me_id, 0.0) >= UNJAM_S
                for m in np.where(hit.any(1))[0]:
                    k = int(np.argmax(hit[m])); along = ss[k] - s; diff = wrap(E[m, 2] - T[k])
                    if jam and int(E[m, 4]) != 0 and abs(E[m, 3]) < 0.3 and (abs(diff) >= 1.05 or along - CAR_L < 0.5):
                        continue   # e1: NPC gridlock breaker (crossing or overlapping stopped NPC)
                    if me_id == 0 and EXPERT_FIX_E1_MUTUAL and abs(E[m, 3]) < 0.3 and D[m].min() > HW + 0.05:
                        cc = next((q for q in self.perc_cars if q['id'] == int(E[m, 4])), None)
                        if cc is not None and self._waits_for_ego(cc):
                            continue   # e1: it waits for me and does not physically block my path
                    lon = (E[m, 0] - P[0, 0]) * math.cos(T[0]) + (E[m, 1] - P[0, 1]) * math.sin(T[0])
                    if lon < (1.0 if abs(diff) < 1.05 else 0.5):
                        continue   # car beside / behind me is not in front of me (avoids mutual blocking)
                    if abs(diff) < 1.05:
                        obs.append((along - HL, E[m, 3] * math.cos(diff), 2.0))
                    else:
                        obs.append((along - HL - 1.0, 0.0, 1.5))
        st = [o for o in self._statics_for(me_id) if o['block']]
        if st:
            B = np.array([[o['p'][0], o['p'][1], o['yaw'], o['L'] / 2, o['W'] / 2] for o in st])
            B = B[np.hypot(B[:, 0] - P[0, 0], B[:, 1] - P[0, 1]) < 48 + B[:, 3]]
            if len(B):
                D = rect_dist(P[None], B[:, 0, None], B[:, 1, None], B[:, 2, None], B[:, 3, None], B[:, 4, None])
                hit = D < HW + 0.3
                if hit.any():
                    k = int(np.min(np.argmax(hit[hit.any(1)], axis=1)))
                    obs.append((ss[k] - s - HL - 0.6, 0.0, 1.0))
        peds = self.perc_peds if me_id == 0 else self.peds
        for pd in peds:
            best = None
            paused = self._paused(pd)   # a pedestrian waiting for me to pass: only its current spot matters
            for tt in ((0.0,) if paused else (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)):
                q = pd['p'] + pd['vel'] * tt
                d = np.linalg.norm(P - q, axis=1); k = int(np.argmin(d))
                if d[k] < 2.2 and ss[k] - s > HL - 0.5:
                    best = ss[k] - s if best is None else min(best, ss[k] - s)
            if best is not None:
                obs.append((best - HL - 1.5, 0.0, 0.5))
        if not rude:
            o2, c2 = self._zone_obs(r, s, v, me_id)
            obs += o2; cap = min(cap, c2)
        return obs, cap

    # ------------------------------------------------------------------ priority zones
    def _zone_obs(self, r, s, v, me_id):
        front = s + HL; obs = []; cap = 99.0
        for z in r.zones:
            if front > z['commit'] + 0.5 or s > z['s1']:
                continue
            if z['line'] - front > 60:
                break
            ego = me_id == 0
            if z.get('stop') and (me_id, z['key']) not in self.stopped_ok and front < z['line'] + 1.0:
                obs.append((max(z['line'] - front, 0.05), 0.0, 0.3))
                break
            blocked = self._blocked(r, s, v, me_id, z)
            vis = True
            if ego and not blocked and ('peek' in z or z.get('vis')) and z['line'] - front < 25:
                vis = self._visible_ok(r, s, v, z)
            if blocked or not vis:
                if front < z['line'] - 1.2:
                    tgt = z['line']
                elif ego and 'peek' in z and front < z['peek'] - 1.0 and not (EXPERT_FIX_E1_PEEK and blocked):
                    tgt = z['peek']; cap = 1.5
                elif ego and not vis and not blocked and 'deep' in z and front < z['deep'] - 1.0:
                    tgt = z['deep']; cap = 1.0
                else:
                    tgt = max(front, min(z['commit'], front + 0.05))
                obs.append((max(tgt - front, 0.05), 0.0, 0.3))
            break
        return obs, cap

    def _paused(self, pd):
        for q in self.peds:
            if q['id'] == pd['id']:
                return bool(q.get('paused'))
        return False

    def _t_need(self, s, v, dist, vmax=6.0, a=2.0):
        """Time to travel dist from speed v (accelerating at a up to vmax)."""
        dist = max(dist, 0.0); v = max(v, 0.0)
        if v >= vmax:
            return dist / vmax
        d_acc = (vmax ** 2 - v ** 2) / (2 * a)
        if dist <= d_acc:
            return (-v + math.sqrt(v * v + 2 * a * dist)) / a
        return (vmax - v) / a + (dist - d_acc) / vmax

    def _blocked(self, r, s, v, me_id, z):
        front = s + HL; ego = me_id == 0
        my_t = self.t_arr.get(me_id, (None, None))
        my_ta = my_t[1] if my_t[0] == z['key'] else None
        jam = EXPERT_FIX_E1_UNJAM and me_id > 0 and self._still.get(me_id, 0.0) >= UNJAM_S
        for c in self._others(me_id):
            cr = c['r']
            if getattr(cr, 'zones', None) is None:
                continue
            if ego and EXPERT_FIX_E1_MUTUAL and c['v'] < 0.3 and self._waits_for_ego(c):
                continue   # e1: it stands still because I am in its way -> it will not move into me (breaks mutual-yield deadlocks)
            if jam and c['id'] != 0 and c['v'] < 0.3:
                continue   # e1: NPC-NPC gridlock breaker (NPCs do not collide with each other in this sim)
            for k in self.mp.conf(r, cr):
                if not (z['s0'] <= k['a0'] <= z['s1']):
                    continue
                so, vo = c['s'], max(c['v'], 0.0)
                if k['kind'] == 'merge' and k['b1'] + 0.5 < so - HL < k['b0'] + CAR_L + 7.0 and vo < 2.0:
                    return True   # no room after the merge point (do not block the circle / lane)
                if so - HL > k['b1'] + 0.5:
                    continue
                if so + HL > k['b0'] - 0.5:
                    return True
                pm = r.prio_at(k['a0']); po = cr.prio_at(k['b0'])
                if pm > po:
                    zo = cr.zone_at(k['b0'])
                    threat = False
                    if ego and zo is not None and vo > 2.5:   # defensive: it cannot stop for its own line any more
                        dl = zo['line'] - (so + HL)
                        threat = vo * vo / (2 * 4.0) > dl + 1.0 and (k['b0'] - so - HL) / vo < 6.0
                    if not threat:
                        continue
                elif pm == po:
                    zo_ = cr.zone_at(k['b0'])
                    if z.get('fcfs') or (EXPERT_FIX_E1_EQSTOP and z.get('stop') and zo_ is not None and zo_.get('stop')):
                        ot = self.t_arr.get(c['id'], (None, None)); zo = zo_
                        if zo is not None and ot[0] == zo['key'] and ot[1] is not None:
                            if my_ta is None or ot[1] < my_ta - 0.05 or (abs(ot[1] - my_ta) <= 0.05 and c['id'] < me_id):
                                return True
                    continue
                dist_o = k['b0'] - (so + HL)
                t_o = dist_o / max(vo, 0.5)
                if z.get('gap') == 'enter':
                    need = self._t_need(s, v, k['a0'] - front + 2.0) + 2.5
                    if t_o < need or (vo > 0.3 and dist_o < vo * vo / 4.0 + vo + 6.0):
                        return True
                else:
                    need = self._t_need(s, v, k['a1'] - front + CAR_L + 1.0) + 1.2
                    if t_o < need:
                        return True
        return False

    def _waits_for_ego(self, c):
        """e1: does (perceived) car c stand because the ego is in its way? Observable geometry only: c's route (turn signal / lane)
        and the ego's own pose. True if the ego body is on c's path within 12 m ahead of c, or the ego occupies a conflict area of
        c's route that c has not reached yet (the same test NPCs use to give way to a car already in the conflict)."""
        e = self.ego; cr = c['r']
        ss = c['s'] + np.arange(HL, HL + 12.01, 0.5); P = cr.pos(np.minimum(ss, cr.length - 0.01))
        if np.min(rect_dist(P, e['x'], e['y'], e['yaw'], HL, HW)) < HW + 0.35:
            return True
        if self.mode != 'drive' or getattr(cr, 'zones', None) is None:
            return False
        so = e['s']
        for k in self.mp.conf(cr, self.route):
            if c['s'] + HL < k['a0'] and so - HL <= k['b1'] + 0.5 and so + HL > k['b0'] - 0.5:
                return True
        return False

    def _lane_held(self, P, k):
        """e1: a perceived car on lane P.lane, before the conflict point (within 60 m), standing still and waiting for the ego."""
        for c in self.perc_cars:
            if getattr(c['r'], 'lane', None) != P.lane or c['v'] >= 0.3:
                continue
            sp, lat = P.project(np.asarray(c['p'], float))
            if abs(lat) < 1.5 and k['b0'] - 60.0 <= sp + HL <= k['b0'] + 1.0 and self._waits_for_ego(c):
                return True
        return False

    def _occluders(self, exclude_static=None, cars=True, max_d=None, origin=None):
        rows = []
        if cars:
            for c in self.cars:
                rows.append((c['p'][0], c['p'][1], c['yaw'], HL - 0.05, HW - 0.05))
        for i, o in enumerate(self.statics):
            if o['occl'] and i != exclude_static:
                rows.append((o['p'][0], o['p'][1], o['yaw'], o['L'] / 2 - 0.02, o['W'] / 2 - 0.02))
        if not rows:
            return np.zeros((0, 5))
        R = np.array(rows)
        if origin is not None and max_d is not None:
            R = R[np.hypot(R[:, 0] - origin[0], R[:, 1] - origin[1]) < max_d + np.maximum(R[:, 3], R[:, 4])]
        return R

    def _los(self, T, occ):
        e = self.ego
        if len(occ) == 0:
            return np.ones(len(T), bool)
        return los_clear(e['x'], e['y'], np.asarray(T, float), occ[:, :2], occ[:, 2], hl=occ[:, 3], hw=occ[:, 4])

    def _visible_ok(self, r, s, v, z):
        """Ego can see far enough along every priority path that crosses its zone (static occluders only)."""
        front = max(s + HL, z['line']); seen = set()
        occ = self._occluders(cars=False, max_d=95, origin=(self.ego['x'], self.ego['y']))
        for P in self.mp.paths:
            if P.lane is None or P.lane in seen or P is r:
                continue
            for k in self.mp.conf(r, P):
                if not (z['s0'] <= k['a0'] <= z['s1']) or (k['kind'] == 'merge' and z.get('gap') == 'enter'):
                    continue
                if P.prio_at(k['b0']) <= r.prio_at(k['a0']) and not z.get('fcfs'):
                    continue
                if z.get('fcfs'):
                    continue
                seen.add(P.lane)
                if EXPERT_FIX_E1_MUTUAL and self._lane_held(P, k):
                    break   # e1: the nearest car coming on this lane stands and waits for me -> anything behind it must stop too
                if z.get('gap') == 'enter':
                    need_t = self._t_need(0.0, 0.0, k['a0'] - front + 2.0) + 2.5
                else:
                    need_t = self._t_need(0.0, 0.0, k['a1'] - front + CAR_L + 1.0) + 1.2
                dneed = min(85.0, 10.0 * need_t) * (0.65 if s + HL >= z.get('deep', 1e9) - 1.0 else 1.0)   # nose in: accept a shorter view
                sp = np.arange(max(0.0, k['b0'] - dneed), k['b0'] - 5.0, 6.0)
                if len(sp) == 0:
                    continue
                if not self._los(P.pos(sp), occ).all():
                    return False
                break
        return True

    def _zone_book(self):
        """Stop-sign bookkeeping (full stop >= 1 s within the stop zone) and arrival times (first come first go)."""
        movers = [(c['id'], c['r'], c['s'], c['v']) for c in self.cars]
        if self.ego is not None and self.mode == 'drive':
            movers.append((0, self.route, self.ego['s'], abs(self.ego['v'])))
        for cid, r, s, v in movers:
            front = s + HL
            for z in r.zones:
                if front > z['commit'] + 0.5 or s > z['s1']:
                    continue
                if z['line'] - 3.0 <= front <= z['line'] + 1.0 and abs(v) < 0.25 and (z.get('stop') or z.get('fcfs')):
                    k = (cid, z['key'])
                    if k not in self.stop_t:
                        self.stop_t[k] = self.t
                        if self.t_arr.get(cid, (None,))[0] != z['key']:
                            self.t_arr[cid] = (z['key'], self.t)
                    if self.t - self.stop_t[k] >= 1.0 - 1e-6:
                        self.stopped_ok.add(k)
                break

    # ------------------------------------------------------------------ perception (static occluders + memory)
    def perceive(self):
        e = self.ego; ex, ey, t = e['x'], e['y'], self.t
        R = sim.PERC_RANGE
        cars = self.cars
        occ_all = self._occluders(cars=False, max_d=R + 5, origin=(ex, ey))
        C = np.array([[c['p'][0], c['p'][1], c['yaw']] for c in cars]) if cars else np.zeros((0, 3))
        dist = np.hypot(C[:, 0] - ex, C[:, 1] - ey) if len(C) else np.zeros(0)
        Cocc = np.column_stack([C[:, :2], C[:, 2], np.full(len(C), HL - 0.05), np.full(len(C), HW - 0.05)]) if len(C) else np.zeros((0, 5))
        if len(C):
            cs, sn = np.cos(C[:, 2]), np.sin(C[:, 2])
            fw = np.stack([cs, sn], 1); lf = np.stack([-sn, cs], 1)
            corners = np.stack([C[:, :2] + a * HL * fw + b * HW * lf for a in (1, -1) for b in (1, -1)], 1)
            for i in np.where(dist < R)[0]:
                ac = math.atan2(C[i, 1] - ey, C[i, 0] - ex)
                rel = wrap(np.arctan2(corners[i, :, 1] - ey, corners[i, :, 0] - ex) - ac)
                T = np.stack([C[i, :2], corners[i, int(np.argmin(rel))], corners[i, int(np.argmax(rel))]])
                sel = [j for j in range(len(C)) if j != i and dist[j] < dist[i] + 3]
                occ = np.vstack([Cocc[sel], occ_all]) if len(occ_all) else Cocc[sel]
                if self._los(T, occ).any():
                    c = cars[i]
                    self.__dict__.setdefault('first_seen', {}).setdefault(c['id'], t)
                    self.trk_c[c['id']] = dict(id=c['id'], p=c['p'].copy(), yaw=c['yaw'], v=c['v'], r=c['r'], s=c['s'], t=t)
        for pd in self.peds:
            dp = math.hypot(pd['p'][0] - ex, pd['p'][1] - ey)
            if dp >= R:
                continue
            ray = np.array([pd['p'][0] - ex, pd['p'][1] - ey]) / max(dp, 1e-6); n = np.array([-ray[1], ray[0]])
            T = np.stack([pd['p'], pd['p'] + 0.3 * n, pd['p'] - 0.3 * n])
            sel = [j for j in range(len(C)) if dist[j] < dp + 3]
            occ = np.vstack([Cocc[sel], occ_all]) if len(occ_all) else Cocc[sel]
            if self._los(T, occ).any():
                self.trk_p[pd['id']] = dict(id=pd['id'], p=pd['p'].copy(), vel=pd['vel'].copy(), t=t)
        for i, o in enumerate(self.statics):
            if i in self.perc_obj:
                continue
            do = math.hypot(o['p'][0] - ex, o['p'][1] - ey)
            if do > R + max(o['L'], o['W']) / 2:
                continue
            f = unit(o['yaw']); l = lnorm(o['yaw'])
            T = [o['p']] + [o['p'] + a * (o['L'] / 2 - 0.05) * f + b * (o['W'] / 2 - 0.05) * l for a in (1, -1) for b in (1, -1)]
            T = np.array([q for q in T if math.hypot(q[0] - ex, q[1] - ey) < R])
            if not len(T):
                continue
            sel = [j for j in range(len(C)) if dist[j] < do + 3]
            occ2 = self._occluders(exclude_static=i, cars=False, max_d=do + 5, origin=(ex, ey))
            occ = np.vstack([Cocc[sel], occ2]) if len(occ2) else Cocc[sel]
            if self._los(T, occ).any():
                self.perc_obj.add(i)
        self.trk_c = {k: v for k, v in self.trk_c.items() if t - v['t'] <= sim.MEMORY_S + 1e-6}
        self.trk_p = {k: v for k, v in self.trk_p.items() if t - v['t'] <= sim.MEMORY_S + 1e-6}
        self.perc_cars = []
        for v in self.trk_c.values():
            dt = t - v['t']
            p = v['p'] + v['v'] * dt * np.array([math.cos(v['yaw']), math.sin(v['yaw'])])
            self.perc_cars.append(dict(id=v['id'], p=p, yaw=v['yaw'], v=v['v'], r=v['r'], s=v['s'] + v['v'] * dt, vis=1 if dt < 1e-6 else 2))
        self.perc_peds = [dict(id=v['id'], p=v['p'] + v['vel'] * (t - v['t']), vel=v['vel'], vis=1 if t - v['t'] < 1e-6 else 2)
                          for v in self.trk_p.values()]

    # ------------------------------------------------------------------ world step (NPCs, peds, spawns)
    def _go_around(self, c_id, r, s, v):
        """Stuck at the inner->outer lane change of a roundabout for > 5 s: drive one more lap (same prefix, s unchanged)."""
        if getattr(r, 'relap', None) is None or abs(v) > 0.2:
            self.stuck.pop(c_id, None); return None
        z = r.zone_at(s + HL)
        if z is None or not z.get('lap') or abs(z['line'] - (s + HL)) > 2.0:
            self.stuck.pop(c_id, None); return None
        t0 = self.stuck.setdefault(c_id, self.t)
        if self.t - t0 < 5.0:
            return None
        self.stuck.pop(c_id, None)
        key = (r.id, 'lap')
        if key not in self.mp.__dict__.setdefault('_laps', {}):
            p = r.relap(len(self.mp.paths)); self.mp.paths.append(p); self.mp._laps[key] = p
        return self.mp._laps[key]

    def _step_world(self):
        if not hasattr(self, 'stuck'):
            self.stuck = {}
        if not hasattr(self, '_still'):
            self._still = {}
        for c in self.cars:
            nr = self._go_around(c['id'], c['r'], c['s'], c['v'])
            if nr is not None:
                c['r'] = nr
        acc = []
        for c in self.cars:
            obs, cap = self.obstacles_s(c['r'], c['s'], c['v'], c['id'], rude=c['pers'] == 'rude')
            acc.append(idm(c['v'], min(c['vd'], c['r'].vmax(c['s']), cap), obs))
        for c, a in zip(self.cars, acc):
            f0 = c['s'] + HL
            if EXPERT_FIX_E1_VIOL and c['pers'] == 'rude' and c.get('viol_t') is None and self.ego is not None:
                z = c['r'].zone_at(f0)
                for z in c['r'].zones:   # a rude car crossing its own give-way line when it should have waited = violation (scorer only)
                    if f0 < z['line'] <= f0 + max(c['v'] + a * DT, 0.0) * DT + 1e-9:
                        if (z.get('stop') and (c['id'], z['key']) not in self.stopped_ok) or self._blocked(c['r'], c['s'], c['v'], c['id'], z):
                            c['viol_t'] = self.t
            c['v'] = max(0.0, c['v'] + a * DT); c['s'] += c['v'] * DT
            c['p'] = c['r'].pos(c['s']); c['yaw'] = float(c['r'].heading(c['s']))
            self._still[c['id']] = self._still.get(c['id'], 0.0) + DT if c['v'] < 0.1 else 0.0
        self.cars = [c for c in self.cars if c['s'] < c['r'].length - 1]
        ents = self._ents(-1)
        for pd in self.peds:
            nxt = pd['p'] + pd['vel'] * 1.0
            # after 4 s of waiting a pedestrian squeezes past STOPPED cars (breaks car->ped->car standstill loops); moving cars still stop it
            near = [q for q in ents if abs(q[0] - nxt[0]) < 6 and abs(q[1] - nxt[1]) < 6
                    and np.min(np.linalg.norm(car_circles(q[0], q[1], q[2]) - nxt, axis=1)) < 1.5] if not pd.get('dash') else []
            pd['wait'] = pd.get('wait', 0.0) + DT if near else 0.0
            blocked = any(pd['wait'] < 4.0 or abs(q[3]) > 0.1 for q in near)
            pd['paused'] = blocked
            pd['squeeze'] = bool(near) and not blocked   # e1: walking around a stopped car (after waiting 4 s)
            if not blocked:
                pd['p'] = pd['p'] + pd['vel'] * DT; pd['left'] -= np.linalg.norm(pd['vel']) * DT
        self.peds = [p for p in self.peds if p['left'] > 0]
        mp = self.mp
        nS = len(mp.spawns); u = self.rng.uniform(size=nS); vs = self.rng.uniform(4, 8, size=nS); ur = self.rng.uniform(size=nS)
        for i, sp in enumerate(mp.spawns):
            if u[i] < self.density * sp.get('rate', 1.0) * DT:
                p0 = mp.paths[sp['routes'][0]].pos(0.0)
                if all(math.hypot(q[0] - p0[0], q[1] - p0[1]) > 14 for q in ents):
                    self._spawn(sp, 0.0, vs[i], ur[i])
        nC = len(mp.crosswalks); pu = self.rng.uniform(size=nC); pdir = self.rng.uniform(size=nC); psp = self.rng.uniform(1.1, 1.6, size=nC)
        for k, cw in enumerate(mp.crosswalks):
            if pu[k] < self.ped_rate * DT:
                sg = 1.0 if pdir[k] < 0.5 else -1.0
                self._add_ped(np.asarray(cw['c']) - sg * cw['half'] * np.asarray(cw['along']), sg * np.asarray(cw['along']) * psp[k], 2 * cw['half'])
        self._zone_book()
        self.t += DT

    def _add_ped(self, p, vel, left, dash=False, amb=False):
        self.next_pid += 1
        self.peds.append(dict(id=self.next_pid, p=np.asarray(p, float), vel=np.asarray(vel, float), left=left, dash=dash, amb=amb))

    # ------------------------------------------------------------------ ego control (signed speed)
    def control(self, wps):
        e = self.ego; v = e['v']
        wps = np.asarray(wps, float)
        nrm = np.linalg.norm(wps, axis=1)
        mv = np.where(nrm > 0.2)[0]
        dirn = 1.0
        if len(mv) and wps[mv[0], 0] < -0.05:
            dirn = -1.0
        pts = [np.zeros(2)]   # keep the part of the plan that moves in the chosen direction (up to the cusp)
        for w_ in wps:
            if (w_[0] - pts[-1][0]) * dirn < -0.05 and np.linalg.norm(w_ - pts[-1]) > 0.1:
                break
            pts.append(w_)
        pts = np.array(pts)
        while len(pts) < 3:
            pts = np.vstack([pts, pts[-1:]])
        cum = cumlen(pts)
        full = cumlen(np.vstack([[0.0, 0.0], wps]))[-1]
        if cum[-1] > 0.3:
            ld = min(max(3.0 if dirn > 0 else 2.0, 0.9 * abs(v)), cum[-1])
            tx = np.interp(ld, cum, pts[:, 0]); ty = np.interp(ld, cum, pts[:, 1])
            steer = math.atan2(2 * WHEELBASE * ty / max(tx * tx + ty * ty, 1e-3), 1.0)
        else:
            steer = e.get('steer_cmd', 0.0)
        e['steer_cmd'] = steer
        u = v * dirn
        a0 = 2 * (cum[1] - u * 0.5) / 0.25; a1 = 2 * (cum[2] - u * 1.0) / 1.0
        au = float(np.clip(0.5 * (a0 + a1), -6.0, 3.0 if dirn > 0 else 1.5))
        if sim.DEADZONE and full < sim.DEADZONE:
            au = min(au, -3.0)
            if CTRL_FIX9 and abs(v) > 1e-6 and (v > 0) != (dirn > 0):
                # cyc9 fix (2026-12-10): a near-empty plan while REVERSING picked dirn=+1 (no waypoint > 0.2 m) and the -3 m/s^2
                # 'brake' then accelerated the car backwards (v -0.8 -> -2.3 m/s in 0.5 s, diag/cyc9_diag.md). Brake against the
                # current motion instead. Forward motion (v >= 0 with dirn > 0) is unchanged.
                dirn = 1.0 if v > 0 else -1.0
                au = -3.0
        return float(np.clip(steer, -0.6, 0.6)), au * dirn, dirn

    def step(self, wps):
        steer, acc, dirn = self.control(wps)
        e = self.ego
        nz = self.rng.normal(size=3); ku = self.rng.uniform()
        if self.dart > 0 and self.mode == 'drive' and e['v'] > 0.5:
            self.dart_steer = 0.9 * self.dart_steer + 0.012 * min(self.dart, 1.5) * nz[0]
            steer += self.dart_steer
            if ku < 0.01 * self.dart and e['v'] > 1.0:
                c, s_ = math.cos(e['yaw']), math.sin(e['yaw']); off = float(np.clip(0.35 * nz[1], -0.6, 0.6))
                e['x'] -= s_ * off; e['y'] += c * off; e['yaw'] = float(wrap(e['yaw'] + float(np.clip(0.05 * nz[2], -0.1, 0.1))))
        v = e['v']
        e['steer'] = steer
        e['x'] += v * math.cos(e['yaw']) * DT; e['y'] += v * math.sin(e['yaw']) * DT
        e['yaw'] = float(wrap(e['yaw'] + v / WHEELBASE * math.tan(steer) * DT))
        vn = v + acc * DT
        if v >= 0 and dirn > 0:
            vn = max(0.0, vn)
        elif v <= 0 and dirn < 0:
            vn = min(0.0, vn)
        elif v > 0:      # must stop before changing direction
            vn = max(0.0, vn)
        else:
            vn = min(0.0, vn)
        e['v'] = float(np.clip(vn, -3.0, 15.0))
        if v < 0:
            self.ev['reverse_m'] += -v * DT
        s_prev = e['s']; lat = 0.0
        if self.mode == 'drive':
            e['s'], lat = self.route.project(np.array([e['x'], e['y']]), e['s'])
        self._nav()
        self._triggers()
        self._step_world()
        self.step_i += 1
        self.perceive()
        self.hist.append((self.t, e['s'], e['v']))
        self.speed_sum += abs(e['v'])
        r = self.route
        if self.mode == 'drive':
            for z in r.zones:   # rolled through a stop sign
                if z.get('stop') and s_prev + HL < z['line'] + 1.0 <= e['s'] + HL and (0, z['key']) not in self.stopped_ok:
                    self.ev['stop_viol'] += 1; self.events.append(dict(t=self.step_i, type='stop_viol'))
            lim = r.limit_at(e['s'])
            if e['v'] > lim + 1.0:
                self.ev['speeding'] += DT
        ec = car_circles(e['x'], e['y'], e['yaw'])
        for c in self.cars:
            if np.linalg.norm(c['p'] - ec[1]) < 7 and np.min(np.linalg.norm(ec[:, None] - car_circles(c['p'][0], c['p'][1], c['yaw'])[None], axis=2)) < 1.9:
                self._collide('collision_car', c); break
        for pd in self.peds:
            dmin = float(np.min(np.linalg.norm(ec - pd['p'], axis=1)))
            self.min_ped_dist = min(self.min_ped_dist, dmin)
            if dmin < 0.95 + 0.35:
                if EXPERT_FIX_E1_PEDPASS and len(self.hist) >= 6 and all(abs(q[2]) < 0.1 for q in self.hist[-6:]):
                    continue   # e1: a standing car cannot hit anyone; the pedestrian walks around it (sim peds have no detour logic)
                self._collide('collision_ped', pd); break
        for o in self.statics:
            if o['block'] and math.hypot(o['p'][0] - e['x'], o['p'][1] - e['y']) < 6 + max(o['L'], o['W']) / 2:
                if np.min(rect_dist(ec, o['p'][0], o['p'][1], o['yaw'], o['L'] / 2, o['W'] / 2)) < HW - 0.02:
                    self._collide('collision_obj', o); break
        if self.mode == 'drive':
            lat_ok = abs(lat) <= 3.5
            if not lat_ok and self.route is not self.route0 and r.marks.get('nominal') is not None:   # bypass: tolerate vs. nominal
                _, l0 = self.mp.paths[r.marks['nominal']].project(np.array([e['x'], e['y']]), e['s'])
                lat_ok = abs(l0) <= 3.5
            if not lat_ok:
                self.ev['off_route'] = 1; self.events.append(dict(t=self.step_i, type='off_route')); self.done = True
            if e['s'] >= r.s_goal and not self.turn_pending:
                self.ev['completed'] = 1; self.done = True
        else:
            if np.linalg.norm(np.array([e['x'], e['y']]) - self.man_origin) > 22:
                self.ev['off_route'] = 1; self.events.append(dict(t=self.step_i, type='off_route')); self.done = True
        if self.step_i >= self.mp.max_steps:
            self.done = True
        return self.done

    def _collide(self, kind, ag):
        e = self.ego; v_prev = self.hist[-2][2] if len(self.hist) > 1 else e['v']
        fault = abs(v_prev) >= 0.5
        why = 'ego fault' if fault else 'hit while stopped'
        if kind == 'collision_obj':   # cyc8 fix (2026-12-10): a static barrier/curb cannot hit the ego -> always ego fault, at any speed
            fault, why = True, 'ego fault (static object)'
        if kind == 'collision_car' and fault:
            fw = np.array([math.cos(e['yaw']), math.sin(e['yaw'])]); rel = ag['p'] - np.array([e['x'], e['y']])
            if rel @ fw < -1.5 and abs(wrap(ag['yaw'] - e['yaw'])) < 0.7 and e['v'] >= 0:
                fault, why = False, 'rear-ended'
            elif EXPERT_FIX_E1_VIOL and ag.get('viol_t') is not None:
                # e1: same rule as GWorld._fault — a rule-breaker (rude car crossing its give-way line) seen too late to stop
                seen = getattr(self, 'first_seen', {}).get(ag['id'])
                t0 = max(ag['viol_t'], seen) if seen is not None else self.t
                h = [q for q in self.hist if q[0] >= t0 - 1e-6]
                if not h:
                    fault, why = False, 'unseen violator'
                else:
                    _, s0_, v0_ = h[0]; v0_ = abs(v0_)
                    if v0_ ** 2 / (2 * 6.0) + v0_ * 0.3 > abs(e['s'] - s0_) + 0.5:
                        fault, why = False, 'rude too late to stop'
                    else:
                        why = 'rude (avoidable)'
        self.ev[kind] = 1; self.ev['coll_fault' if fault else 'coll_unavoid'] = 1
        if kind == 'collision_obj':
            self.ev['collision_car'] = 1
        self.events.append(dict(t=self.step_i, type=kind, fault=fault, why=why, other=ag.get('pers', ag.get('kind'))))
        self.done = True

    # ------------------------------------------------------------------ navigation (world-level, uses ego perception only)
    def _nav(self):
        mp, e = self.mp, self.ego; eg = mp.ego
        if 'bypass' in eg and not self.switched and any(i in self.perc_obj for i in eg['obstacle_ids']):
            if e['s'] < eg['bypass_from']:
                self.route = mp.paths[eg['bypass']]; self.switched = True
                self.events.append(dict(t=self.step_i, type='note', label='장애물 발견 → 옆 차로로 비켜 갈 계획'))
        if 'barrier' in eg and self.rerouted is None and eg['barrier'] in self.perc_obj:
            if e['s'] + HL < eg['decide_s']:
                self.route = mp.paths[eg['alt']]; self.rerouted = 'alt'
                self.events.append(dict(t=self.step_i, type='note', label='통제 발견 → 다른 길로 재탐색'))
            else:
                self.rerouted = 'turn'; self.turn_pending = True
                self.events.append(dict(t=self.step_i, type='note', label='막힘 발견 → 돌려 나가기'))
        if self.mode == 'drive':
            nr = self._go_around(0, self.route, e['s'], e['v'])
            if nr is not None:
                self.route = nr
                self.events.append(dict(t=self.step_i, type='note', label='진출 차로 변경 못 함 → 한 바퀴 더'))
        if self.turn_pending and self.mode == 'drive':
            b = self.statics[eg['barrier']]
            if abs(e['v']) < 0.3 and math.hypot(b['p'][0] - e['x'], b['p'][1] - e['y']) < 25:
                self.mode = 'man'; self.route = mp.paths[eg['ret']]; self.man_origin = np.array([e['x'], e['y']])
                self.events.append(dict(t=self.step_i, type='note', label='방향 전환 시작 (후진 포함)'))
                man_progress(self)   # s7 (cyc8): init the maneuver plan now, so the student's nav token is valid from the first man step
        elif self.mode == 'man':
            man_progress(self)
            r = self.route
            s, lat = r.project(np.array([e['x'], e['y']]))
            if abs(lat) < 1.0 and abs(wrap(e['yaw'] - float(r.heading(s)))) < 0.3 and e['v'] >= 0:
                self.mode = 'drive'; self.turn_pending = False; e['s'] = s; self.ego_s_start = min(self.ego_s_start, s)
                self.events.append(dict(t=self.step_i, type='note', label='방향 전환 완료'))

    def _triggers(self):
        e = self.ego
        for i, tg in enumerate(self.mp.triggers):
            if self.trig_done[i]:
                continue
            if math.hypot(tg['at'][0] - e['x'], tg['at'][1] - e['y']) < tg['dist'] and e['v'] > 0.5:
                self.trig_done[i] = True
                if tg['kind'] == 'ped':
                    self._add_ped(tg['p'], tg['vel'], tg['left'], dash=True, amb=True)
                    self.events.append(dict(t=self.step_i, type='danger', label=tg.get('label', '보행자 튀어나옴')))
                else:
                    r = self.mp.paths[tg['route']]
                    c = dict(id=self.next_id, r=r, s=tg.get('s', 0.0), v=tg.get('v', 3.0), vd=tg.get('vd', 5.0), p=r.pos(tg.get('s', 0.0)),
                             yaw=float(r.heading(tg.get('s', 0.0))), pers='rude' if tg.get('rude') else 'normal', L=CAR_L, W=CAR_W, viol_t=None, amb=True)
                    self.cars.append(c); self.next_id += 1
                    self.events.append(dict(t=self.step_i, type='danger', label=tg.get('label', '차가 튀어나옴')))

    # ------------------------------------------------------------------ metrics
    def progress(self):
        r = self.route
        if self.mode != 'drive':
            return 0.5
        return float(np.clip((self.ego['s'] - self.ego_s_start) / max(1.0, r.s_goal - self.ego_s_start), 0, 1))

    def metrics(self):
        m = dict(self.ev)
        m['progress'] = self.progress(); m['steps'] = self.step_i
        m['avg_speed'] = self.speed_sum / max(1, self.step_i)
        m['timeout'] = int(not m['completed'] and not m['collision_car'] and not m['collision_ped'] and not m['off_route'])
        return m


# ======================================================================= expert
def blind_cap(w, r, s):
    """Visibility-limited speed: blind openings (known from the map) ahead -> be able to stop before them."""
    cap = 99.0; front = s + HL
    if not w.mp.blind:
        return cap
    occ = None
    for b in w.mp.blind:
        key = (r.id, id(b))
        if key not in w.__dict__.setdefault('_bcache', {}):
            sb, lat = r.project(np.asarray(b['p']))
            w._bcache[key] = (sb, lat)
        sb, lat = w._bcache[key]
        d = sb - front
        if not (-1.0 < d < 30.0) or abs(lat) > 7.0:
            continue
        if occ is None:
            occ = w._occluders(cars=True, max_d=40, origin=(w.ego['x'], w.ego['y']))
        if w._los(np.asarray([b['inner']]), occ).all():
            continue
        cap = min(cap, max(b.get('vmin', 2.0), math.sqrt(2 * 2.5 * max(0.0, d - 1.0)) + b.get('vmin', 2.0) * 0.5))
    return cap


def expert_plan_s(w):
    if w.mode == 'man':
        return man_plan(w)
    e = w.ego; r = w.route
    s, v = e['s'], max(e['v'], 0.0)
    obs, cap = w.obstacles_s(r, s, v, 0)
    cap = min(cap, blind_cap(w, r, s))
    if w.turn_pending:
        b = w.statics[w.mp.ego['barrier']]
        sb, _ = r.project(b['p'], s)
        obs.append((max(sb - (s + HL) - w.mp.ego.get('turn_gap', 7.0), 0.05), 0.0, 0.3))
    s0_ = s; out = []
    for i in range(1, 41):
        cur = [(g + vo * (i - 1) * DT - (s - s0_), vo, z) for g, vo, z in obs]
        a = idm(v, min(r.vmax(s), cap), cur, b=3.0, T=1.5)
        v = max(0.0, v + a * DT); s += v * DT
        if i % 5 == 0:
            out.append(min(s, r.length - 0.3))
    if EXPERT_FIX11 and not w.turn_pending:
        # cyc11: stop-sign label with margin. The x10 expert creeps (IDM, s0 0.3) to ~0.3-0.75 m before the line and only stops
        # because its plan drops below the 0.5 m controller deadzone there (labels straddle 0.5 m at d 0.5-1 m, diag/cyc11_diag.md).
        # Cap the label positions at the stop point (front = line - STOP_BACK11) while the stop is not yet made -> plan length
        # < 0.5 m from d ~ 1.3 m and a zero (hold) plan once the front is at/after the stop point. Nothing else changes.
        front = e['s'] + HL
        for z in r.zones:
            if front <= z['commit'] + 0.5 and e['s'] <= z['s1']:
                if z.get('stop') and (0, z['key']) not in w.stopped_ok:
                    cap_s = max(e['s'], z['line'] - STOP_BACK11 - HL)
                    out = [min(x, cap_s) for x in out]
                break
    P = r.pos(np.array(out))
    return to_ego(P, e['x'], e['y'], e['yaw'])


# ---------- turn-around (U-turn / multi-point turn) ----------
def plan_turnaround(x, y, th, yl, yr, xw, xb=-60.0, delta=0.52, margin=0.35, step=0.05, dirn0=1):
    """Road frame (axis = original travel dir, + y = left). Curbs at y=yl (>0) and y=-yr, barrier face at x=xw.
    Alternate forward-left / reverse-right arcs until the heading is reversed. Returns [(pts (N,3) x,y,th, dirn)].
    s4: a pose already inside the margin (e.g. a student that drove 10-20 cm too far) may still move if the step does not
    reduce its clearance any further -> the planner recovers instead of returning 0 segments. dirn0 = first arc direction."""
    def clr(x, y, th):
        c, s_ = math.cos(th), math.sin(th); m = 1e9
        for a in (HL, -HL):
            for b in (HW, -HW):
                cx = x + a * c - b * s_; cy = y + a * s_ + b * c
                if cx < xb:
                    return -1e9
                m = min(m, yl - cy, cy + yr, xw - cx)
        return m

    def bad(x, y, th, c_now):
        c = clr(x, y, th)
        return c < margin and c < c_now - 1e-6
    segs = []; dirn = dirn0; st = delta * dirn0
    if abs(wrap(th - math.pi)) < 0.25:   # already turned: no arcs, only the join (avoids endless 0.3 m arcs)
        return segs, (x, y, th)
    for it in range(12):
        pts = [(x, y, th)]; dist = 0.0
        while dist < 16.0:
            nx = x + dirn * step * math.cos(th); ny = y + dirn * step * math.sin(th)
            nth = th + dirn * step / WHEELBASE * math.tan(st)
            if bad(nx, ny, nth, clr(x, y, th)):
                break
            x, y, th = nx, ny, nth; dist += step; pts.append((x, y, th))
            if abs(wrap(th - math.pi)) < 0.06:
                break
        if dist > 0.2:
            segs.append((np.array(pts), dirn))
        if abs(wrap(th - math.pi)) < 0.25:
            break
        dirn, st = -dirn, -st
    return segs, (x, y, th)


def man_segments(w, dirn0=1):
    """Plan the turn-around from the ego's current pose (world frame segments incl. the final join onto the return path)."""
    eg = w.mp.ego; fr = eg['frame']   # dict(o, th, yl, yr, xw)
    o, th0 = np.asarray(fr['o']), fr['th']
    c, s_ = math.cos(th0), math.sin(th0)
    e = w.ego; d = np.array([e['x'], e['y']]) - o
    x, y = d[0] * c + d[1] * s_, -d[0] * s_ + d[1] * c; th = wrap(e['yaw'] - th0)
    segs, (xf, yf, thf) = plan_turnaround(x, y, th, fr['yl'], fr['yr'], fr['xw'], dirn0=dirn0)
    out = []
    for pts, dirn in segs:
        W_ = np.stack([o[0] + pts[:, 0] * c - pts[:, 1] * s_, o[1] + pts[:, 0] * s_ + pts[:, 1] * c], 1)
        out.append((resample(W_, 0.1) if len(W_) > 2 else W_, dirn))
    # join: forward from the final pose onto the return path
    r = w.mp.paths[eg['ret']]
    pf = o + np.array([xf * c - yf * s_, xf * s_ + yf * c]); hf = th0 + thf
    sj, _ = r.project(pf); sj = sj + 9.0
    J = bez(pf, unit(hf), r.pos(sj), unit(float(r.heading(sj))), n=50)
    out.append((resample(J, 0.1), 1))
    return out


def man_progress(w):
    """Navigation layer of the turn-around (called by SWorld._nav every step in 'man' mode, whoever drives):
    tracks the current segment, advances at the cusp (rem < 0.6 m and |v| < 0.12 for 0.5 s, or a 2 s stall),
    replans the rest from the actual pose (first arc opposite to the one just driven) and on > 1 m drift."""
    e = w.ego; xy = np.array([e['x'], e['y']])
    xm = w._xm
    if xm is None:
        xm = w._xm = dict(segs=man_segments(w), i=0, k=0, slow=0, still=0)
    segs = xm['segs']
    pts, dirn = segs[xm['i']]
    d = np.linalg.norm(pts - xy, axis=1); k = int(np.argmin(d[xm['k']:])) + xm['k']; xm['k'] = k
    rem = (len(pts) - 1 - k) * 0.1
    xm['slow'] = xm['slow'] + 1 if (rem < 0.6 and abs(e['v']) < 0.12) else 0
    xm['still'] = xm['still'] + 1 if abs(e['v']) < 0.05 else 0
    last = xm['i'] >= len(segs) - 1
    if not last and (xm['slow'] >= 5 or xm['still'] >= 20):
        xm['segs'] = segs[:xm['i'] + 1] + man_segments(w, dirn0=-dirn); xm['i'] += 1
        xm['k'] = 0; xm['slow'] = xm['still'] = 0
    elif d[k] > 1.0:   # drifted: replan from here, same direction as now
        xm['segs'] = segs[:xm['i']] + man_segments(w, dirn0=dirn); xm['k'] = 0; xm['slow'] = xm['still'] = 0
    elif last and xm['still'] >= 20:   # stuck on the join: replan it
        xm['segs'] = segs[:xm['i']] + man_segments(w, dirn0=1); xm['k'] = 0; xm['still'] = 0


def man_nav(w):
    """Nav features for the student (ego frame): gear (+1 fwd / -1 rev), current segment end pose (x, y, dyaw), remaining m.
    Zeros outside 'man' mode. The final join segment counts as forward with its end at the join point."""
    if w.mode != 'man' or w._xm is None:
        return np.zeros(7, np.float32)
    e = w.ego; xm = w._xm; pts, dirn = xm['segs'][xm['i']]
    end = pts[-1]; prev = pts[max(0, len(pts) - 3)]
    hd = math.atan2(end[1] - prev[1], end[0] - prev[0]) if np.linalg.norm(end - prev) > 1e-6 else e['yaw']
    if dirn < 0:
        hd = hd + math.pi   # driving direction of a reverse arc is opposite to the car heading
    c, s_ = math.cos(e['yaw']), math.sin(e['yaw']); dx, dy = end[0] - e['x'], end[1] - e['y']
    rem = (len(pts) - 1 - xm['k']) * 0.1; dth = wrap(hd - e['yaw'])
    return np.array([1.0 if dirn > 0 else 0.0, 1.0 if dirn < 0 else 0.0, (c * dx + s_ * dy) / 5.0, (-s_ * dx + c * dy) / 5.0,
                     math.cos(dth), math.sin(dth), rem / 5.0], np.float32)


def man_plan(w):
    """Expert waypoints in 'man' mode (reads the nav state, does not advance it). s4: the label stops at the cusp of the
    current segment (no folding into the next one); only the final join continues onto the return path. No dwell."""
    e = w.ego
    if w._xm is None:
        man_progress(w)
    xm = w._xm; segs = xm['segs']
    i, k = xm['i'], xm['k']; v = abs(e['v']) if (e['v'] >= 0) == (segs[i][1] > 0) else 0.0
    out = []; pos = segs[i][0][k].copy()
    r = w.mp.paths[w.mp.ego['ret']]
    tail = None; u10 = None
    for t_ in range(1, 41):
        if tail is not None:
            tail += min(v, 3.0) * DT; v = min(3.0, v + 0.5 * DT); pos = r.pos(tail)
        else:
            pts, dirn = segs[i]
            rem = (len(pts) - 1 - k) * 0.1
            fix10 = EXPERT_FIX10 and dirn < 0 and i < len(segs) - 1
            if fix10:
                if u10 is None:
                    u10 = k * 0.1
                rem = max((len(pts) - 1) * 0.1 - u10, 0.0)   # cyc10: speed target from the continuous label position
            vmax = 1.6 if dirn > 0 else 1.2
            if i == len(segs) - 1:
                vmax = 2.5
            vt = min(vmax, math.sqrt(2 * 0.7 * max(rem, 0.0))) if i < len(segs) - 1 else vmax
            v = min(vt, v + 1.0 * DT) if v < vt else max(vt, v - 1.5 * DT)
            adv = v * DT; dq = int(round(adv / 0.1)) if adv >= 0.05 else (1 if adv > 0.02 else 0)
            k_old = k; k = min(len(pts) - 1, k + dq)   # = x9 (same index advance)
            pos = pts[k]
            if fix10:
                # cyc10: reverse cusp approach. The quantised index advance above moves the label at ~1.0 m/s right up to the
                # cusp (any v in 0.2-1.5 m/s -> 0.1 m per step) and the car only stops through the controller dead-zone brake
                # (plan < 0.5 m) -> hard stop from ~1 m/s. Here the label position u (m, continuous) advances by the same
                # quantised step but at most sqrt(2 A rem) (A = EXPERT_A10, floor = creep 0.1 m/s) -> smooth deceleration to
                # the cusp. Far from the cusp (rem > v^2 / 2A) the label is unchanged.
                Lseg = (len(pts) - 1) * 0.1; rem_u = max(Lseg - u10, 0.0)
                vcap = max(0.1, math.sqrt(2 * EXPERT_A10 * rem_u))
                step_q = dq * 0.1 if (dq > 0 or rem_u > 0.3) else 0.01   # creep over the last 0.3 m when the quantised step is 0
                u10 = min(Lseg, u10 + min(step_q, vcap * DT))
                j = min(int(u10 / 0.1), len(pts) - 2); f = u10 / 0.1 - j
                pos = pts[j] * (1 - f) + pts[j + 1] * f
            if k >= len(pts) - 1 and i == len(segs) - 1:
                tail, _ = r.project(pos); tail = float(tail)
        if t_ % 5 == 0:
            out.append(pos.copy())
    return to_ego(np.array(out), e['x'], e['y'], e['yaw'])


# ======================================================================= family builders
def _lanes_add(lanes, pts, typ):
    lanes.append((np.asarray(pts, float), typ))


def _cw(c, along, half):
    return dict(c=np.asarray(c, float), along=np.asarray(along, float) / np.linalg.norm(along), half=float(half))


# ---------------------------------------------------------------- 1. roundabout
ROT_HELD = dict(n=6, Ri=21.5, lw=3.25, phis=[0, 48, 118, 180, 232, 298])


def build_rot(seed, held=False):
    g = np.random.default_rng(seed + 31_000)
    if held:
        n, Ri, lw = ROT_HELD['n'], ROT_HELD['Ri'], ROT_HELD['lw']
        rot = float(g.uniform(-math.pi, math.pi))
        phis = [math.radians(a) + rot for a in ROT_HELD['phis']]
    else:
        n = int(g.choice([4, 5, 6], p=[0.2, 0.4, 0.4]))
        Ri = float(g.uniform(14, 19) if g.uniform() < 0.55 else g.uniform(25, 32))
        if n == 6:
            Ri = max(Ri, 16.0)
        lw = float(g.uniform(3.4, 3.8)); rot = float(g.uniform(-math.pi, math.pi))
        jit = {4: 12, 5: 8, 6: 4}[n]
        phis = [2 * math.pi * k / n + math.radians(g.uniform(-jit, jit)) + rot for k in range(n)]
    med, apron, LEGL = 1.0, 1.0, 75.0
    R1 = Ri + apron + lw / 2; R2 = R1 + lw; Ro = R2 + lw / 2; de = Ro + 3.0
    o_in = [med + lw / 2, med + 1.5 * lw]; o_out = med + lw / 2
    Rl = [R1, R2]
    ent_a = [math.atan2(o, de) + 0.2 for o in o_in]          # join angle offsets (inner, outer)
    ex_a = math.atan2(o_out, de) + 0.2
    paths, zones_all = [], []
    lane_key = {}

    def ang_norm(a, ref):   # a >= ref
        while a < ref:
            a += 2 * math.pi
        while a >= ref + 2 * math.pi:
            a -= 2 * math.pi
        return a

    def mk(k, lane, j, start_lane=None, lc_at=None, pid=None, laps=0):
        """Path entering from leg k in lane (0 inner, 1 outer), leaving at leg j. start_lane != lane -> lane change on the approach."""
        u, nn = unit(phis[k]), lnorm(phis[k])
        B = Builder(); zones = []
        sl = lane if start_lane is None else start_lane
        dd = np.arange(de + LEGL, de - 1e-6, -0.5)
        if sl == lane:
            B.add(dd[:, None] * u + o_in[lane] * nn)
        else:
            f = sstep((lc_at[0] - dd) / (lc_at[0] - lc_at[1]))   # 0 before lc start, 1 after
            off = o_in[sl] + (o_in[lane] - o_in[sl]) * f
            B.add(dd[:, None] * u + off[:, None] * nn)
            s_lc0 = float(np.interp(-lc_at[0], -dd, cumlen(dd[:, None] * u + off[:, None] * nn)))
            zones.append(dict(s0=s_lc0 - 1, s1=s_lc0 + (lc_at[0] - lc_at[1]) + 3, prio=0, line=s_lc0 - 2.0 + HL, gap='clear'))
        s_entry = B.length()
        aj = phis[k] + ent_a[lane]
        q = Rl[lane] * unit(aj); B.add(bez(B.P[-1], -u, q, lnorm(aj), 50))
        s_join = B.length()
        zones.append(dict(s0=s_entry - 1, s1=s_join + 3, prio=0, line=s_entry, gap='clear'))
        a_exit = ang_norm(phis[j] - ex_a, aj + 0.05) + 2 * math.pi * laps
        if lane == 1:
            B.add(arc((0, 0), R2, aj, a_exit))
        else:
            # start the change to the outer lane only after the last entry (of the leg before the exit) has joined
            prev = max((ang_norm(phis[q] + max(ent_a), aj) for q in range(n) if ang_norm(phis[q] + max(ent_a), aj) < a_exit - 0.1), default=aj)
            a_lc0 = max(a_exit - 15.0 / R1 - 0.08, prev + 0.12)
            if a_lc0 < aj + 0.05 or (a_exit - 0.08 - a_lc0) * R1 < 6.0:
                return None
            B.add(arc((0, 0), R1, aj, a_lc0))
            s_l0 = B.length()
            aa = np.linspace(a_lc0, a_exit - 0.08, 40); rr = R1 + (R2 - R1) * sstep((aa - a_lc0) / (aa[-1] - a_lc0))
            B.add(np.stack([rr * np.cos(aa), rr * np.sin(aa)], 1))
            B.add(arc((0, 0), R2, a_exit - 0.08, a_exit))
            zones.append(dict(s0=s_l0 - 1, s1=s_l0 + 18, prio=0, line=s_l0 + HL - 1.0, gap='clear', lap=True))
        uj, nj = unit(phis[j]), lnorm(phis[j])
        B.add(bez(B.P[-1], lnorm(a_exit), de * uj - o_out * nj, uj, 50))
        s_out = B.length()
        B.add(np.arange(de, de + LEGL + 0.01, 1.0)[:, None] * uj - o_out * nj)
        rel = wrap(phis[j] - (phis[k] + math.pi))
        turn = 0 if rel > 0.6 else (2 if rel < -0.6 else 1)
        lk = ('in', k, sl, lane if sl != lane else None)
        p = Path(B.P, pid, zones=zones, turn=turn, marks=dict(entry=s_entry, join=s_join, out=s_out),
                 goal=s_out + 30.0, lane=lk, name=f'rot k{k} l{lane} j{j}' + (f' +{laps}lap' if laps else ''))
        p.relap = (lambda nid: mk(k, lane, j, start_lane, lc_at, nid, laps + 1)) if lane == 0 and laps < 2 else None
        return p

    def lane_for(k, j):
        rel = wrap(phis[j] - (phis[k] + math.pi))
        return 0 if rel > 0.6 else 1      # left / U-ish -> inner (1차로), right / straight -> outer (2차로)

    spawns = []
    for k in range(n):
        for lane in (0, 1):
            ids, wts = [], []
            for j in range(n):
                if j == k or lane_for(k, j) != lane:
                    continue
                p = mk(k, lane, j, pid=len(paths))
                if p is not None:
                    paths.append(p); ids.append(p.id); wts.append(1.0)
            if ids:
                spawns.append(dict(routes=ids, w=wts, fill=55, rate=0.35))
    # ego
    k = int(g.integers(n)); j = int((k + 1 + g.integers(n - 1)) % n); lane = lane_for(k, j)
    if mk(k, lane, j) is None:
        lane = 1
    wrong = g.uniform() < 0.5
    lc = (de + float(g.uniform(30, 40)), de + float(g.uniform(14, 20)))
    ep = mk(k, lane, j, start_lane=1 - lane if wrong else None, lc_at=lc, pid=len(paths)); paths.append(ep)
    # lanes for tokens / drawing
    lanes = []
    for kk in range(n):
        u, nn = unit(phis[kk]), lnorm(phis[kk]); dd = np.arange(de + LEGL, de - 1e-6, -1.0)
        for o in o_in:
            _lanes_add(lanes, dd[:, None] * u + o * nn, 0)
        _lanes_add(lanes, dd[::-1, None] * u - o_out * nn, 2)
    for R_ in Rl:
        _lanes_add(lanes, arc((0, 0), R_, 0, 2 * math.pi, 1.0), 1)
    statics = []
    for kk in range(n):
        u, nn = unit(phis[kk]), lnorm(phis[kk])
        statics.append(S('yield', de * u + (med + 2 * lw + 0.8) * nn, phis[kk] + math.pi, 0.3, 0.3, block=False))
    tags = ['회전교차로', ('1차로(안쪽)' if lane == 0 else '2차로(바깥)')]
    if wrong:
        tags.append('진입 전 차로 변경')
    draw = dict(kind='rot', Ri=Ri, apron=apron, R1=R1, R2=R2, Ro=Ro, de=de, lw=lw, med=med, legl=LEGL,
                legs=[dict(phi=p) for p in phis])
    s0 = float(g.uniform(8, 22))
    ego = dict(route=ep.id, s0=s0, v0=float(g.uniform(4, 8)))
    return SMap(f'rot{"_h" if held else ""}_{seed}', 'rot', '회전교차로 (연산교차로형, 시험)' if held else '회전교차로', paths, lanes, statics,
                spawns, ego, draw, max_steps=1200, warmup=160, density=(0.05, 0.11), held=held, tags=tags,
                params=dict(n=n, Ri=round(Ri, 1), lw=round(lw, 2), ego_lane=lane, wrong_start=bool(wrong)))


# ---------------------------------------------------------------- shared: unsignalized junction with arbitrary arms
def leg_axis(c, phi, length, bend=None, step=0.5):
    """Outward axis polyline of an arm: straight, optionally then an arc (d0, R, ang) and straight again."""
    d = np.arange(0, length + 1e-6, step); hd = np.full(len(d), float(phi))
    if bend:
        d0, R, ang = bend; m = d > d0
        hd[m] = phi + np.sign(ang) * np.minimum(d[m] - d0, abs(ang) * R) / R
    xy = np.zeros((len(d), 2)); xy[1:] = np.cumsum(np.stack([np.cos(hd[:-1]), np.sin(hd[:-1])], 1) * step, 0)
    return xy + np.asarray(c, float), hd, d


class Arm:
    def __init__(self, i, c, phi, length, lw, H, bend=None, minor=False):
        self.i, self.phi, self.lw, self.H, self.minor = i, phi, lw, H, minor
        self.xy, self.hd, self.d = leg_axis(c, phi, length, bend)
        self.n = np.stack([-np.sin(self.hd), np.cos(self.hd)], 1)

    def lane_in(self, d0=None, d1=None):   # inbound lane (toward the junction), from far (d1) to d0
        m = (self.d >= (d0 if d0 is not None else self.H)) & (self.d <= (d1 if d1 is not None else self.d[-1]))
        return (self.xy[m] + 0.5 * self.lw * self.n[m])[::-1]

    def lane_out(self, d0=None):
        m = self.d >= (d0 if d0 is not None else self.H)
        return self.xy[m] - 0.5 * self.lw * self.n[m]

    def at(self, d, o=0.0):
        i = int(np.clip(round(d / 0.5), 0, len(self.d) - 1))
        return self.xy[i] + o * self.n[i], float(self.hd[i])


def junction_paths(arms, ctrl, paths, H, pid0=0, skip=(), cw_half=None):
    """All arm-to-arm paths of one unsignalized junction. ctrl: 'allstop' | 'twoway' (minor arms stop) | 'free'."""
    out = {}
    for a in arms:
        for b in arms:
            if a is b or (a.i, b.i) in skip:
                continue
            B = Builder()
            B.add(a.lane_in())
            s_box0 = B.length()
            p0, h0 = a.at(H, 0.5 * a.lw); p1, h1 = b.at(H, -0.5 * b.lw)
            B.add(bez(p0, -unit(h0), p1, unit(h1), 40))
            s_box1 = B.length()
            B.add(b.lane_out())
            rel = wrap(b.phi - (a.phi + math.pi)); turn = 0 if rel > 0.6 else (2 if rel < -0.6 else 1)
            zones = []
            stopc = ctrl == 'allstop' or (ctrl == 'twoway' and a.minor)
            if stopc:
                line = s_box0 - 3.5
                zones.append(dict(s0=line - 2, s1=s_box1 + 2, prio=0, stop=True, line=line, fcfs=ctrl == 'allstop',
                                  peek=s_box0 + 1.0, deep=s_box0 + max(1.5, H - a.lw - 0.6), gap='clear'))
                if ctrl == 'allstop':
                    del zones[-1]['peek'], zones[-1]['deep']
            elif ctrl == 'twoway' and turn == 0:
                zones.append(dict(s0=s_box0 - 1, s1=s_box1 + 2, prio=1, line=s_box0 - 0.5, gap='clear'))
            p = Path(B.P, pid0 + len(paths), zones=zones, turn=turn, marks=dict(box0=s_box0, box1=s_box1), goal=s_box1 + 30,
                     lane=('j', a.i), name=f'arm{a.i}->arm{b.i}')
            paths.append(p); out[(a.i, b.i)] = p
    return out


def junction_draw(arms, H, lw, ctrl, sw=2.5):
    legs = []
    for a in arms:
        m = a.d >= H - 0.5
        legs.append(dict(cl=a.xy[m][::2].round(2).tolist(), hd=a.hd[m][::2].round(4).tolist(), minor=a.minor, lw=lw))
    return dict(kind='junction', H=H, lw=lw, ctrl=ctrl, sw=sw, legs=legs, c=[0.0, 0.0])


# ---------------------------------------------------------------- 2. unsignalized
UNS_HELD = dict(lw=3.1, skew=18.0, setback=2.5, ctrl='twoway', legs=4)


def build_uns(seed, held=False):
    g = np.random.default_rng(seed + 32_000)
    if held:
        lw, skew, sb, ctrl, nleg = UNS_HELD['lw'], UNS_HELD['skew'], UNS_HELD['setback'], UNS_HELD['ctrl'], UNS_HELD['legs']
        skew *= (1 if g.uniform() < 0.5 else -1)
    else:
        lw = float(g.uniform(3.3, 3.8)); skew = float(g.uniform(-10, 10)); sb = float(g.uniform(3.2, 7.0))
        ctrl = 'allstop' if g.uniform() < 0.4 else 'twoway'; nleg = 4 if g.uniform() < 0.7 else 3
    wide = UNS_WIDE12 and not held
    aw13 = ALLWAY13 and not held
    if aw13:   # cyc13 training-only: all-way-stop heavy, varied arrival order / timing (own rng; base draws unchanged)
        g3 = np.random.default_rng(seed + 62_000)
        if g3.uniform() < 0.75:
            ctrl = 'allstop'
        s0_13, v0_13 = float(g3.uniform(6, 40)), float(g3.uniform(1.5, 9.0))
        dlo13 = float(g3.uniform(0.03, 0.08)); dens13 = (dlo13, dlo13 + float(g3.uniform(0.02, 0.07)))
    if UNS_CTRL13 and not held:   # cyc13 eval slice: force the control type (e.g. allstop) on training-range geometry
        ctrl = UNS_CTRL13
    if wide:   # cyc12 training-only variety (own rng -> the base draws below are unchanged; held maps never touched)
        g2 = np.random.default_rng(seed + 52_000)
        lw = unif_excl(g2, 2.9, 3.9, 3.0, 3.2); skew = float(unif_excl(g2, 0.0, 26.0, 16.5, 19.5)) * (1 if g2.uniform() < 0.5 else -1)
        sb = unif_excl(g2, 1.6, 7.0, 2.3, 2.7)
        dlo = float(g2.uniform(0.02, 0.06)); dens12 = (dlo, dlo + float(g2.uniform(0.02, 0.08)))
        rude12 = float(g2.uniform(0.0, 0.2)); vds12 = float(g2.uniform(0.75, 1.2)); v0_12 = float(g2.uniform(1.5, 9.0))
        pleft12 = 0.5
    rot = float(g.uniform(-math.pi, math.pi)); sk = math.radians(skew)
    H = lw + 2.5 + 6.0 * abs(math.sin(sk))
    phis = [rot, rot + math.pi / 2 + sk, rot + math.pi, rot + 3 * math.pi / 2 + sk]
    drop = int(g.integers(4)) if nleg == 3 else -1   # (bug fix: the index used to be redrawn per element -> 0..4 arms)
    keep = [i for i in range(4) if i != drop]
    major = [0, 2] if (0 in keep and 2 in keep) else [1, 3]
    arms = [Arm(i, (0, 0), phis[i], 70.0, lw, H, minor=(ctrl == 'twoway' and i not in major)) for i in keep]
    paths = []
    by = junction_paths(arms, ctrl, paths, H)
    spawns = []
    for a in arms:
        ids = [p.id for (i, _), p in by.items() if i == a.i]
        tw = [1.0 if paths[i].turn == 1 else 0.6 for i in ids]
        spawns.append(dict(routes=ids, w=tw, fill=45, rate=0.5 if a.minor else 1.0))
    # corner buildings (occlude the view along the crossing road)
    statics = []
    for ia in range(len(arms)):
        a, b = arms[ia], arms[(ia + 1) % len(arms)]
        if (b.phi - a.phi) % (2 * math.pi) > math.pi * 0.9:   # wide corner of a T: no building in the way
            continue
        # corner region between arm a (its left side, +n) and arm b (its right side, -n): a building with sides parallel
        # to arm a, pushed out along a until all its corners keep the setback from both roads
        ua, na = unit(a.phi), lnorm(a.phi); nb = lnorm(b.phi)
        dA = lw + sb; La, Da = float(g.uniform(12, 20)), float(g.uniform(10, 16))
        for t0 in np.arange(dA, 60.0, 0.5):
            cs = [(dA + 0.01 + dd) * na + tt * ua for tt in (t0, t0 + La) for dd in (0.0, Da)]
            if all(-(q @ nb) >= dA for q in cs):
                cen = (dA + Da / 2) * na + (t0 + La / 2) * ua
                statics.append(S('wall', cen, a.phi, La, Da, block=True, occl=True, h=float(g.uniform(6, 11))))
                break
    for a in arms:
        if ctrl == 'allstop' or a.minor:
            p, h = a.at(H + 3.5, 0.5 * a.lw + lw / 2 + 0.9)
            statics.append(S('stop', p, h + math.pi, 0.3, 0.3, block=False))
    crosswalks = []
    for a in arms:
        p, h = a.at(H + 1.5)
        crosswalks.append(_cw(p, lnorm(h), lw + 1.5))
    lanes = []
    for a in arms:
        _lanes_add(lanes, a.lane_in(), 0); _lanes_add(lanes, a.lane_out(), 2)
    for p in paths:
        _lanes_add(lanes, p.pts[int(p.marks['box0'] / RES):int(p.marks['box1'] / RES) + 1], 1)
    # ego
    ego_arms = [a for a in arms if a.minor] if (ctrl == 'twoway' and g.uniform() < 0.55) else arms
    if ctrl == 'twoway' and not held and g.uniform() < (pleft12 if wide else 0.3):   # unprotected left on the major road
        cand = [p for (i, j), p in by.items() if not arms[[x.i for x in arms].index(i)].minor and p.turn == 0]
    else:
        cand = []
    if not cand:   # (also when the major road has no left turn, e.g. some 3-leg layouts) -> any route from the ego arms
        cand = [p for (i, j), p in by.items() if i in [x.i for x in ego_arms]] or list(by.values())
    if held and g.uniform() < 0.5:
        cand = [p for (i, j), p in by.items() if not arms[[x.i for x in arms].index(i)].minor and p.turn == 0] or cand
    base = cand[int(g.integers(len(cand)))]
    ep = Path(base.pts, len(paths), zones=base.zones, turn=base.turn, marks=base.marks, goal=base.s_goal, lane=base.lane, name='ego ' + base.name)
    paths.append(ep)
    a_ego = arms[[x.i for x in arms].index(base.lane[1])]
    tags = ['무신호 교차로', '4방향 일시정지' if ctrl == 'allstop' else ('일시정지(부도로)' if a_ego.minor else ('비보호 좌회전' if base.turn == 0 else '우선도로'))]
    tags.append(['좌회전', '직진', '우회전'][base.turn])
    draw = junction_draw(arms, H, lw, ctrl)
    ego = dict(route=ep.id, s0=float(g.uniform(12, 30)), v0=float(g.uniform(4, 8)))
    prm = dict(lw=round(lw, 2), skew=round(skew, 1), setback=round(sb, 1), ctrl=ctrl, legs=nleg)
    dens, rude = (0.03, 0.07), (0.12 if held else 0.04)
    if aw13:
        ego['s0'], ego['v0'] = s0_13, v0_13; dens = dens13
        prm.update(allway13=True, dens=[round(x, 3) for x in dens], v0=round(v0_13, 2), s0=round(s0_13, 1))
    if wide:
        ego['v0'] = v0_12; dens, rude = dens12, rude12
        prm.update(wide12=True, dens=[round(x, 3) for x in dens], rude=round(rude, 3), vd_scale=round(vds12, 2), v0=round(v0_12, 2))
    smp = SMap(f'uns{"_h" if held else ""}_{seed}', 'uns', '무신호 교차로 (기울어진·좁은 시야, 시험)' if held else '무신호 교차로', paths, lanes,
               statics, spawns, ego, draw, crosswalks=crosswalks, max_steps=1000, warmup=120, density=dens,
               ped_rate=(0.0, 0.05), held=held, tags=tags, rude=rude, params=prm)
    if wide:
        smp.vd_scale = vds12
    return smp


# ---------------------------------------------------------------- 3. obstacle in the lane
OBS_HELD = dict(lw=3.0, kind='work', zone_len=26.0, R=140.0)


def road_axis(g, length, R=None, rot=0.0, step=0.5):
    d = np.arange(0, length + 1e-6, step)
    if R is None:
        hd = np.full(len(d), rot)
    else:
        hd = rot + np.clip(d - 40, 0, None) / R * (1 if g.uniform() < 0.5 else -1)
    xy = np.zeros((len(d), 2)); xy[1:] = np.cumsum(np.stack([np.cos(hd[:-1]), np.sin(hd[:-1])], 1) * step, 0)
    return xy, hd


def unif_excl(g, lo, hi, a, b):
    """Uniform on [lo, a] U [b, hi] (exclusion band (a, b) around a held-out value). One rng draw."""
    u = float(g.uniform(0, (a - lo) + (hi - b)))
    return lo + u if u < a - lo else b + (u - (a - lo))


# s2 (cycle 3): training ranges widened so they BRACKET the held-out values (small exclusion band around each) -> the held-out
# test is now interpolation, not extrapolation. s1 ranges in comments.
def build_obs(seed, held=False):
    g = np.random.default_rng(seed + 33_000)
    rot = float(g.uniform(-math.pi, math.pi))
    if held:
        lw, kind, zl, R = OBS_HELD['lw'], OBS_HELD['kind'], OBS_HELD['zone_len'], OBS_HELD['R']
    else:
        # s1: lw 3.2-3.8, zone 8-18, R None 60% / 220-600
        lw = unif_excl(g, 2.9, 3.8, 2.95, 3.05); kind = str(g.choice(['parked', 'double', 'broken', 'work'], p=[0.3, 0.2, 0.2, 0.3]))
        zl = unif_excl(g, 8, 34, 24, 28); R = None if g.uniform() < 0.4 else unif_excl(g, 100, 600, 130, 150)
    L = 230.0
    axis, hd = road_axis(g, L, R, rot)
    nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
    ego_lane = axis - 0.5 * lw * nrm; opp_lane = (axis + 0.5 * lw * nrm)[::-1]
    s_obs = float(g.uniform(85, 110))
    ia = int(s_obs / 0.5)
    pos = lambda s, o: axis[int(np.clip(s / 0.5, 0, len(axis) - 1))] + o * nrm[int(np.clip(s / 0.5, 0, len(axis) - 1))]
    hdg = lambda s: float(hd[int(np.clip(s / 0.5, 0, len(hd) - 1))])
    statics = []; obst = []
    if kind in ('parked', 'double', 'broken'):
        o = {'parked': -0.5 * lw - 0.45, 'double': -0.5 * lw + 0.05, 'broken': -0.5 * lw + float(g.uniform(-0.1, 0.3))}[kind]
        yaw = hdg(s_obs) + (float(g.uniform(-0.12, 0.12)) if kind == 'broken' else 0.0)
        Lc = float(g.uniform(4.4, 6.5)) if kind != 'broken' else CAR_L
        statics.append(S('car', pos(s_obs, o), yaw, Lc, 2.0, block=True, occl=True, hazard=kind != 'parked', h=1.5 if Lc < 5.5 else 2.6))
        obst.append(len(statics) - 1)
        back, frontS = s_obs - Lc / 2, s_obs + Lc / 2
        if kind == 'broken':
            statics.append(S('cone', pos(back - 7.0, -0.5 * lw), hdg(back - 7), 0.4, 0.4)); obst.append(len(statics) - 1)
            back -= 7.2
        left_edge = o + 1.0
    else:
        back, frontS = s_obs - zl / 2, s_obs + zl / 2
        n_taper = 5
        for q in range(n_taper):   # taper from the curb to the lane middle
            sq = back + q * 2.5; oq = -lw + (lw * 0.75) * q / (n_taper - 1)
            statics.append(S('cone', pos(sq, oq), hdg(sq), 0.4, 0.4)); obst.append(len(statics) - 1)
        for sq in np.arange(back + n_taper * 2.5, frontS + 0.01, 3.0):
            statics.append(S('cone', pos(sq, -0.25 * lw), hdg(sq), 0.4, 0.4)); obst.append(len(statics) - 1)
        statics.append(S('barrier', pos(back + 6, -0.6 * lw), hdg(back + 6), 0.4, 1.6, block=True, occl=False))
        obst.append(len(statics) - 1)
        left_edge = -0.25 * lw + 0.2
    shift = min(lw + 0.2, (left_edge + 0.5 * lw) + 0.7 + HW)
    paths = []
    sE = np.arange(len(ego_lane)) * 0.5
    nominal = Path(ego_lane, 0, turn=1, lane=('ego',), name='ego lane'); paths.append(nominal)
    a0, a1 = back - 26, back - 16; b0, b1 = back - 12, back - 1; c0, c1 = frontS + 2, frontS + 15
    pk = float(np.clip(lw - 2.4 - 0.35, 0.2, 0.8))   # peek offset: stay out of the oncoming lane's conflict corridor
    off = pk * sstep((sE - a0) / (a1 - a0)) + (shift - pk) * sstep((sE - b0) / (b1 - b0))
    off = off - shift * sstep((sE - c0) / (c1 - c0))
    bp = offset_line(ego_lane, off)
    zone = dict(s0=b0 - 1, s1=c1, prio=0, line=b0 + HL, peek=b0 + HL + 3.0, deep=b0 + HL + 7.0, gap='enter', vis=True)
    bypass = Path(bp, 1, zones=[zone], turn=1, lane=('ego',), name='bypass', marks=dict(nominal=0)); paths.append(bypass)
    oppP = Path(opp_lane, 2, turn=1, lane=('opp',), name='oncoming')
    cf = find_conflicts(oppP, bypass)
    if cf:   # oncoming drivers stop short of the obstacle area while someone is passing it in their lane
        q0, q1 = min(k['a0'] for k in cf), max(k['a1'] for k in cf)
        oppP = Path(opp_lane, 2, turn=1, lane=('opp',), name='oncoming', zones=[dict(s0=q0 - 1, s1=q1, prio=2, line=q0 - 3.0, gap='clear')])
    paths.append(oppP)
    spawns = [dict(routes=[2], w=[1.0], fill=200, rate=1.0), dict(routes=[1], w=[1.0], fill=0, rate=0.15)]
    lanes = []
    _lanes_add(lanes, ego_lane, 0); _lanes_add(lanes, opp_lane, 2)
    # s3: the detour itself as 10 m connector-type lane chunks over [a0 - 5, c1 + 5] -> once the ego takes the bypass the route mask
    # switches to these chunks (lateral reference). Present in the map tokens before the obstacle is seen (weak prior, like a nav map).
    i0, i1 = int(max(0, a0 - 5) / 0.5), int(min(sE[-1], c1 + 5) / 0.5)
    for k in range(i0, i1, 20):
        _lanes_add(lanes, bp[k:min(i1, k + 20) + 1], 1)
    tags = ['장애물 회피', dict(parked='주차 차량', double='이중 주차', broken='고장 차량', work='공사 구간')[kind]]
    draw = dict(kind='road', cl=axis[::2].round(2).tolist(), hd=hd[::2].round(4).tolist(), lw=lw, center='double', shoulder=0.6)
    # ego starts well before the obstacle; perception detects it within 90 m
    ego = dict(route=0, s0=float(g.uniform(5, 15)), v0=float(g.uniform(5, 9)), bypass=1, obstacle_ids=obst, bypass_from=b0 - 2)
    return SMap(f'obs{"_h" if held else ""}_{seed}', 'obs', '장애물 회피 (긴 공사 구간·좁은 굽은 길, 시험)' if held else '장애물 회피', paths, lanes, statics,
                spawns, ego, draw, max_steps=900, warmup=200, density=(0.04, 0.12), held=held, tags=tags,
                params=dict(kind=kind, lw=round(lw, 2), zone_len=round(zl, 1) if kind == 'work' else None, R=R, shift=round(shift, 2)))


# ---------------------------------------------------------------- 4. road closed / dead end -> reroute or turn around
CLO_HELD = dict(lw=3.0, shoulder=0.45, bend=75.0, after=34.0)


def build_clo(seed, held=False):
    g = np.random.default_rng(seed + 34_000)
    rot = float(g.uniform(-math.pi, math.pi))
    if held:
        lw, sh, variant = CLO_HELD['lw'], CLO_HELD['shoulder'], 'far'
        bang = math.radians(CLO_HELD['bend']); after = CLO_HELD['after']
    else:
        # s1: lw 3.2-3.7, shoulder 0.7-1.6, after 22-30 (bend already bracketed: 45-65 | 85-100 around 75)
        lw = unif_excl(g, 2.9, 3.7, 2.95, 3.05); sh = unif_excl(g, 0.3, 1.6, 0.4, 0.5)
        variant = 'near' if g.uniform() < 0.35 else 'far'
        bang = math.radians(float(g.uniform(45, 65) if g.uniform() < 0.5 else g.uniform(85, 100))); after = unif_excl(g, 22, 42, 32, 36)
    H = lw + 2.5
    sgn = 1 if g.uniform() < 0.5 else -1
    if variant == 'near':
        side_len, bend, dbar = 90.0, None, float(g.uniform(20, 32))
    else:
        d0, Rb = 28.0, float(g.uniform(30, 50))
        bend = (d0, Rb, sgn * bang)
        dbar = d0 + bang * Rb + after
        side_len = dbar + 30.0
    phis = [rot, rot + math.pi, rot - math.pi / 2]          # main E, main W, side S (T junction)
    arms = [Arm(0, (0, 0), phis[0], 80.0, lw, H), Arm(1, (0, 0), phis[1], 80.0, lw, H),
            Arm(2, (0, 0), phis[2], side_len, lw, H, bend=bend, minor=True)]
    paths = []
    by = junction_paths(arms, 'twoway', paths, H)
    # ego: approach from W (arm1) turning right into the side road, or from E (arm0) turning left (unprotected)
    from_w = g.uniform() < 0.6
    ai = 1 if from_w else 0
    base = by[(ai, 2)]; alt = by[(ai, 0 if from_w else 1)]
    ego_p = Path(base.pts, len(paths), zones=base.zones, turn=base.turn, marks=base.marks, goal=base.length - 10, lane=base.lane, name='ego (closed)')
    paths.append(ego_p)
    alt_p = Path(alt.pts, len(paths), zones=alt.zones, turn=alt.turn, marks=alt.marks, goal=alt.s_goal, lane=alt.lane, name='ego alt')
    paths.append(alt_p)
    side = arms[2]
    pb, hb = side.at(dbar)
    statics = [S('barrier', pb, hb, 0.5, 2 * (lw + sh), block=True, occl=False, h=1.1)]
    bar_i = 0
    statics.append(S('limit', side.at(dbar - 1.0, -lw - sh + 0.3)[0], hb + math.pi, 0.3, 0.3, block=False, val=0.0, sign='closed'))
    # return path: side road inbound lane from just before the barrier, through the junction, continuing the original direction
    back_to = 0 if from_w else 1
    Bp = Builder()
    Bp.add(side.lane_in(H, dbar - 2.0))
    s_box0 = Bp.length()
    p0, h0 = side.at(H, 0.5 * lw); out_arm = arms[back_to]; p1, h1 = out_arm.at(H, -0.5 * lw)
    Bp.add(bez(p0, -unit(h0), p1, unit(h1), 40)); s_box1 = Bp.length(); Bp.add(out_arm.lane_out())
    zr = dict(s0=s_box0 - 5.5, s1=s_box1 + 2, prio=0, stop=True, line=s_box0 - 3.5, peek=s_box0 + 1.0, deep=s_box0 + 0.5 * lw + 0.9, gap='clear')
    ret = Path(Bp.P, len(paths), zones=[zr], turn=2 if from_w else 0, marks=dict(box0=s_box0, box1=s_box1), goal=s_box1 + 30,
               lane=('j', 2), name='return'); paths.append(ret)
    # curbs near the turning area (block) + roadside buildings inside the bend (occlude)
    for dd in np.arange(max(H + 6, dbar - 40), dbar + 1.0, 4.0):
        for o in (lw + sh + 0.2, -(lw + sh + 0.2)):
            p, h = side.at(dd + 2.0, o)
            statics.append(S('curb', p, h, 4.2, 0.4, block=True, occl=False, h=0.15))
    if bend:
        inner = 1 if sgn > 0 else -1
        # building on the junction corner inside the bend: the closure is hidden until the ego is past the bend
        a_phi, b_phi = (phis[2], phis[0]) if sgn > 0 else (phis[1], phis[2])
        ua, na, nb = unit(a_phi), lnorm(a_phi), lnorm(b_phi); dA = lw + 3.0
        for t0 in np.arange(dA, 40.0, 0.5):
            cs = [(dA + 0.01 + dd) * na + tt * ua for tt in (t0, t0 + 22.0) for dd in (0.0, 22.0)]
            if all(-(q @ nb) >= dA for q in cs):
                statics.append(S('wall', (dA + 11.0) * na + (t0 + 11.0) * ua, a_phi, 22.0, 22.0, block=True, occl=True, h=9.0)); break
        for dd in np.arange(bend[0] - 4, bend[0] + bang * bend[1] + 6, 9.0):
            p, h = side.at(dd, inner * (lw + sh + 6.0))
            statics.append(S('wall', p, h, 8.0, 8.0, block=True, occl=True, h=float(g.uniform(6, 10))))
    # traffic only on the main road (nobody else drives into the closed road)
    spawns = []
    for a in arms[:2]:
        ids = [p.id for (i, j), p in by.items() if i == a.i and j != 2]
        spawns.append(dict(routes=ids, w=[1.0] * len(ids), fill=50, rate=1.0))
    lanes = []
    for a in arms:
        _lanes_add(lanes, a.lane_in(), 0); _lanes_add(lanes, a.lane_out(), 2)
    for p in paths[:len(by)]:
        _lanes_add(lanes, p.pts[int(p.marks['box0'] / RES):int(p.marks['box1'] / RES) + 1], 1)
    stopsign = side.at(H + 3.5, 0.5 * lw + lw / 2 + 0.9)
    statics.append(S('stop', stopsign[0], stopsign[1] + math.pi, 0.3, 0.3, block=False))
    # turn-around frame: road axis at the barrier, + x = original travel direction (outward along the side arm)
    pa, ha = side.at(dbar)
    frame = dict(o=pa.tolist(), th=ha, yl=lw + sh, yr=lw + sh, xw=-0.25)
    tags = ['도로 통제', '경로 재탐색' if variant == 'near' else '막다른 길 · 후진 방향전환']
    draw = junction_draw(arms, H, lw, 'twoway'); draw['shoulder'] = sh
    ego = dict(route=ego_p.id, s0=float(g.uniform(10, 25)), v0=float(g.uniform(4, 8)), barrier=bar_i, alt=alt_p.id, ret=ret.id,
               decide_s=float(ego_p.marks['box0']) - 1.0, frame=frame, turn_gap=6.5)
    return SMap(f'clo{"_h" if held else ""}_{seed}', 'clo', '막다른 길 (좁은 길·급한 굽음, 시험)' if held else '도로 통제', paths, lanes, statics,
                spawns, ego, draw, max_steps=1500, warmup=100, density=(0.03, 0.07), held=held, tags=tags,
                params=dict(variant=variant, lw=round(lw, 2), shoulder=round(sh, 2), bend_deg=round(math.degrees(bang), 1) if bend else 0,
                            dbar=round(dbar, 1), width=round(2 * (lw + sh), 2)))


# ---------------------------------------------------------------- 5. alley (blind openings) and school zone
ALY_HELD = dict(width=4.4, trig=9.0, speed=2.6)
SCH_HELD = dict(trig=11.0, speed=3.2, lw=3.1)


def build_aly(seed, held=False):
    g = np.random.default_rng(seed + 35_000)
    rot = float(g.uniform(-math.pi, math.pi))
    if held:
        W, trig, psp = ALY_HELD['width'], ALY_HELD['trig'], ALY_HELD['speed']
    else:
        W = float(g.uniform(4.8, 6.2)); trig = float(g.uniform(11, 18)); psp = float(g.uniform(1.2, 2.2))
    L = 150.0
    axis, hd = road_axis(g, L, None, rot)
    nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
    lane = axis - 0.6 * nrm
    at = lambda s, o: axis[int(np.clip(s / 0.5, 0, len(axis) - 1))] + o * nrm[int(np.clip(s / 0.5, 0, len(axis) - 1))]
    statics = []; blind = []; openings = []
    for side in (1, -1):
        s = 0.0
        while s < L:
            ln = float(g.uniform(7, 18))
            if s > 25 and s + ln < L - 10 and g.uniform() < 0.45:
                gap = float(g.uniform(3.0, 4.5)); openings.append((s + gap / 2, side, gap)); s += gap; continue
            depth = float(g.uniform(6, 10))
            statics.append(S('wall', at(s + ln / 2, side * (W / 2 + 0.2 + depth / 2)), rot, ln - 0.2, depth, block=True, occl=True,
                             h=float(g.uniform(5, 12))))
            s += ln
    if not openings:
        openings.append((60.0, 1, 4.0))
    for so, side, gap in openings:
        blind.append(dict(p=at(so, side * W / 2), inner=at(so, side * (W / 2 + 4.0)), vmin=2.0))
    # the scripted surprise: a pedestrian (70 %) or a car (30 %) from one opening
    so, side, gap = openings[int(g.integers(len(openings)))]
    paths = [Path(lane, 0, limits=[(0, L, 7.0)], lane=('alley',), name='alley')]
    trig_at = at(so - trig, 0)
    triggers = []; tags = ['골목', '사각지대']
    if g.uniform() < 0.7 or held:
        p0 = at(so, side * (W / 2 + 2.0)); vel = -side * nrm[int(so / 0.5)] * psp
        triggers.append(dict(kind='ped', at=trig_at, dist=1.5, p=p0, vel=vel, left=W + 4.0, label='골목에서 보행자 튀어나옴'))
        tags.append('보행자 튀어나옴')
    else:
        B = Builder(); st = at(so, side * (W / 2 + 14.0)); en = at(so, side * (W / 2 - 0.5))
        B.add(seg(st, en)); hd_s = float(hd[int(so / 0.5)])
        q = at(so + 9.0, -0.6)   # turns into the alley ahead of the ego (same direction)
        B.add(bez(B.P[-1], -side * nrm[int(so / 0.5)], q, unit(hd_s), 30)); B.add(seg(q, at(L, -0.6)))
        rude = g.uniform() < 0.5
        zline = B.s_of(at(so, side * (W / 2 + 1.0)))
        cp = Path(B.P, 1, zones=[dict(s0=zline - 1, s1=zline + 12, prio=0, line=zline, gap='clear')], limits=[(0, 999, 6.0)],
                  lane=('drive',), name='driveway')
        paths.append(cp)
        triggers.append(dict(kind='car', at=trig_at, dist=12.0, route=1, s=0.0, v=4.0, vd=5.0, rude=bool(rude),
                             label='골목에서 차가 나옴' + (' (안 멈춤)' if rude else '')))
        tags.append('차 튀어나옴')
    lanes = [(lane, 0)]
    draw = dict(kind='alley', cl=axis[::2].round(2).tolist(), hd=hd[::2].round(4).tolist(), width=W)
    statics.append(S('limit', at(8, -W / 2 - 0.3), rot + math.pi, 0.3, 0.3, block=False, val=7.0))
    ego = dict(route=0, s0=float(g.uniform(4, 12)), v0=float(g.uniform(3, 6)))
    return SMap(f'aly{"_h" if held else ""}_{seed}', 'aly', '골목 (더 좁고 늦게 튀어나옴, 시험)' if held else '골목', paths, lanes, statics, [],
                ego, draw, blind=blind, triggers=triggers, max_steps=600, warmup=0, density=(0, 0), held=held, tags=tags,
                params=dict(width=round(W, 2), trig=round(trig, 1), ped_speed=round(psp, 2), openings=len(openings)))


def build_sch(seed, held=False):
    g = np.random.default_rng(seed + 36_000)
    rot = float(g.uniform(-math.pi, math.pi))
    if held:
        lw, trig, psp = SCH_HELD['lw'], SCH_HELD['trig'], SCH_HELD['speed']
    else:
        lw = float(g.uniform(3.3, 3.8)); trig = float(g.uniform(13, 22)); psp = float(g.uniform(1.5, 2.8))
    L = 200.0; pk = 2.3
    axis, hd = road_axis(g, L, None, rot)
    nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
    ego_lane = axis - 0.5 * lw * nrm; opp = (axis + 0.5 * lw * nrm)[::-1]
    at = lambda s, o: axis[int(np.clip(s / 0.5, 0, len(axis) - 1))] + o * nrm[int(np.clip(s / 0.5, 0, len(axis) - 1))]
    z0, z1 = float(g.uniform(50, 65)), float(g.uniform(150, 170)); vlim = 30 / 3.6
    statics = []; gaps = []
    s = z0 + 8
    while s < z1 - 8:
        if g.uniform() < 0.25:
            gaps.append(s + 1.0); s += 2.0; continue
        statics.append(S('car', at(s + 2.6, -lw - pk / 2), rot, float(g.uniform(4.3, 5.0)), 1.9, block=True, occl=True, h=float(g.choice([1.5, 1.5, 2.2]))))
        s += 5.6
    if not gaps:
        gaps.append(z0 + 40)
    for so in (z0, z1):
        statics.append(S('limit', at(so, -lw - pk - 0.4), rot + math.pi, 0.3, 0.3, block=False, val=vlim if so == z0 else 10.0, sign='school' if so == z0 else 'end'))
    sg = gaps[int(g.integers(len(gaps)))]
    paths = [Path(ego_lane, 0, limits=[(z0, z1, vlim)], lane=('ego',), name='school road'),
             Path(opp, 1, limits=[(L - z1, L - z0, vlim)], lane=('opp',), name='oncoming')]
    triggers = [dict(kind='ped', at=at(sg - trig, -0.5 * lw), dist=1.5, p=at(sg, -lw - pk / 2), vel=nrm[int(sg / 0.5)] * psp,
                     left=2 * lw + pk + 2, label='주차 차 사이에서 어린이 튀어나옴')]
    blind = [dict(p=at(q, -lw), inner=at(q, -lw - pk / 2), vmin=5.5) for q in gaps]
    lanes = [(ego_lane, 0), (opp, 2)]
    draw = dict(kind='road', cl=axis[::2].round(2).tolist(), hd=hd[::2].round(4).tolist(), lw=lw, center='double', shoulder=pk,
                school=[z0, z1])
    ego = dict(route=0, s0=float(g.uniform(5, 20)), v0=float(g.uniform(6, 9)))
    return SMap(f'sch{"_h" if held else ""}_{seed}', 'sch', '어린이 보호구역 (늦게·빨리 튀어나옴, 시험)' if held else '어린이 보호구역', paths, lanes,
                statics, [dict(routes=[1], w=[1.0], fill=200, rate=1.0)], ego, draw, blind=blind, triggers=triggers, max_steps=800,
                warmup=150, density=(0.03, 0.08), held=held, tags=['어린이 보호구역', '30 km/h', '어린이 튀어나옴'],
                params=dict(lw=round(lw, 2), trig=round(trig, 1), child_speed=round(psp, 2), zone=[round(z0), round(z1)]))


BUILDERS = dict(rot=build_rot, uns=build_uns, obs=build_obs, clo=build_clo, aly=build_aly, sch=build_sch)
FAMILIES = list(BUILDERS)


def random_scenario(seed, fams=None, held=False):
    """Training draw: family chosen from the seed (procedural params inside each builder)."""
    fams = fams or FAMILIES
    fam = fams[int(np.random.default_rng(seed + 5_550_000).integers(len(fams)))]
    return BUILDERS[fam](seed, held=held)


# ======================================================================= student inputs (new interface)
EXPERT_FIX10 = __import__('os').environ.get('EXPERT_FIX10', '0') == '1'   # cyc10: smooth reverse-cusp approach in man_plan (labels); default off = x9 expert
EXPERT_A10 = float(__import__('os').environ.get('EXPERT_A10', '0.3'))   # cyc10: decel of the cusp-approach profile (m/s^2)
ALLWAY13 = __import__('os').environ.get('ALLWAY13', '0') == '1'   # cyc13: training-only all-way-stop heavy uns (75 % allstop, varied ego s0/v0, density); default off
UNS_CTRL13 = __import__('os').environ.get('UNS_CTRL13', '')   # cyc13: force uns control type on held=False maps (eval all-way slice: 'allstop'); default '' = off
UNS_WIDE12 = __import__('os').environ.get('UNS_WIDE12', '0') == '1'   # cyc12: training-only uns variety (sight lines, skew, density, rude share, NPC speed, arrival speed); default off
EXPERT_FIX11 = __import__('os').environ.get('EXPERT_FIX11', '0') == '1'   # cyc11: stop-sign label stops at line - STOP_BACK11 (expert_plan_s); default off = x10 expert
STOP_BACK11 = float(__import__('os').environ.get('STOP_BACK11', '0.8'))
CTRL_FIX9 = __import__('os').environ.get('CTRL_FIX9', '1') == '1'   # cyc9: deadzone brake against the current motion (SWorld.control); env CTRL_FIX9=0 -> x8 behaviour
_E = __import__('os').environ.get
# ---- e1 (2026-12-13): answer-key fixes, one flag each, default OFF (= r2 / EVAL-R1 behaviour). See drive_sim_e1/diag/e1_diag.md.
EXPERT_FIX_E1_MUTUAL = _E('EXPERT_FIX_E1_MUTUAL', '0') == '1'    # expert: a stopped car that is waiting for ME is not a threat (mutual-yield deadlock)
EXPERT_FIX_E1_PEEK = _E('EXPERT_FIX_E1_PEEK', '0') == '1'        # expert: creep to the peek point only to GET A VIEW, not while a known car has the right of way
EXPERT_FIX_E1_EQSTOP = _E('EXPERT_FIX_E1_EQSTOP', '0') == '1'    # rule (expert+NPC): two stop-sign approaches with equal priority -> first come first go
EXPERT_FIX_E1_UNJAM = _E('EXPERT_FIX_E1_UNJAM', '0') == '1'      # sim (NPC): an NPC standing >= UNJAM_S ignores stopped crossing NPCs (NPC-NPC gridlock)
EXPERT_FIX_E1_PEDPASS = _E('EXPERT_FIX_E1_PEDPASS', '0') == '1'  # sim (ped): a pedestrian squeezing past a stopped car walks around it (no 'collision')
EXPERT_FIX_E1_VIOL = _E('EXPERT_FIX_E1_VIOL', '0') == '1'        # scorer: rule-breaking (rude) NPC seen too late to stop -> not ego fault (as GWorld)
UNJAM_S = 6.0
MAX_OBJ = 40   # s2: was 24 (dead-ends show 28-35 statics). Nearest-first truncation (objs_obs). Old students keep their own count (net.max_obj)


def lane_chunks_s(mp):
    """Same semantics as maps.lane_chunks_g: (C,10,2) chunk points, type (C,), route mask (R,C) for every path."""
    pts, typ = [], []
    for P, t in mp.lanes:
        P = resample(P, 0.5)
        n = max(1, int(round(cumlen(P)[-1] / 20.0))); cum = cumlen(P); ks = np.linspace(0, cum[-1], n + 1)
        for a, b in zip(ks[:-1], ks[1:]):
            q = np.linspace(a, b, 10)
            pts.append(np.stack([np.interp(q, cum, P[:, 0]), np.interp(q, cum, P[:, 1])], 1)); typ.append(t)
    pts = np.array(pts, np.float32)
    mask = np.zeros((len(mp.paths), len(pts)), np.float32)
    flat = pts.reshape(-1, 2)
    for r in mp.paths:
        d, _ = cKDTree(r.pts).query(flat)
        d = d.reshape(len(pts), 10)
        mask[r.id] = (d.max(1) < 1.2).astype(np.float32)
    return pts, np.array(typ, np.int64), mask


def objs_obs(w, max_obj=MAX_OBJ):
    """Perceived static objects (world frame): x, y, yaw, L, W, kind, value. Statics stay known once seen."""
    e = w.ego; out = np.zeros((max_obj, 7), np.float32); m = np.zeros(max_obj, np.float32)
    idx = sorted(w.perc_obj, key=lambda i: math.hypot(w.statics[i]['p'][0] - e['x'], w.statics[i]['p'][1] - e['y']))[:max_obj]
    for j, i in enumerate(idx):
        o = w.statics[i]; k = o['kind']
        kk = OBJ_KIND_OF.get('yield_' if k == 'yield' else k, 6)
        if o.get('sign') == 'closed':
            kk = OBJ_KIND_OF['barrier']
        out[j] = [o['p'][0], o['p'][1], o['yaw'], o['L'], o['W'], kk, o['val']]; m[j] = 1
    return out, m


def nav_cmd(w):
    """(cmd 0 left/1 straight/2 right/3 turn-around, distance to the next stop/yield line (m, 60 if none))."""
    if w.turn_pending or w.mode == 'man':
        return CMD_UTURN, 0.0
    r = w.route; front = w.ego['s'] + HL; d = 60.0
    for z in r.zones:
        if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
            d = z['line'] - front; break
    return int(r.turn), float(d)


def stop_done(w):
    """s6 'stop completed' bit: 1 if the ego already made its full stop (>= 1 s, |v| < 0.25 within [line-3, line+1]) at the
    current stop-sign zone (same zone choice as nav_cmd). Ego history + map stop line only (= what the student could know).
    0 at yield / fcfs-free zones, with no zone ahead, while turn_pending and in man mode."""
    if w.turn_pending or w.mode == 'man':
        return 0.0
    r = w.route; front = w.ego['s'] + HL
    for z in r.zones:
        if front <= z['commit'] + 0.5 and w.ego['s'] <= z['s1']:
            return float(bool(z.get('stop')) and (0, z['key']) in w.stopped_ok)
    return 0.0


def sample_s(w, max_obj=None):
    """One training sample (world frame raw, like gen_g.sample) + the new fields: objs/obj_m, cmd in 0..3, own=3 (no signal),
    signed ego speed (negative = reversing)."""
    o = sim.observe(w, car_r=90.0, max_cars=24, ped_r=60.0, perceived=True)
    ob, om = objs_obs(w, max_obj or MAX_OBJ)
    cmd, stopd = nav_cmd(w)
    return dict(ego=o['ego'], cars=o['cars'], car_m=o['car_m'], peds=o['peds'], ped_m=o['ped_m'], objs=ob, obj_m=om,
                route=np.int16(w.route.id), cmd=np.int8(cmd), own=np.int8(OWN_NONE), stopd=np.float32(stopd), nav=man_nav(w), sdone=np.float32(stop_done(w)))


def build_tokens_s(b, M, sig_range=80.0):
    """Tokens for the scenario student (batch). Differences to maps.build_tokens_g:
    ego token = [v/10 (signed), cmd one-hot(4), stopd/SC, own one-hot(4)] (10 dims instead of 8);
    extra 'obj' tokens = [x/SC, y/SC, cos dyaw, sin dyaw, L/5, W/5, kind one-hot(7), value/10] (14 dims)."""
    import torch
    import model as mdl
    F = torch.nn.functional
    toks, pad = _base_tokens(b, M, sig_range)
    ego = b['ego']; yaw = ego[:, 2]
    ego_tok = torch.cat([(ego[:, 3] / 10).unsqueeze(1), F.one_hot(b['cmd'].long(), 4).float(), (b['stopd'] / mdl.SC).clamp(-1, 2).unsqueeze(1),
                         F.one_hot(b['own'].long(), 4).float()], 1)
    toks['ego'] = ego_tok.unsqueeze(1)
    ob = b['objs']; c, s = torch.cos(yaw), torch.sin(yaw)
    dx = ob[..., 0] - ego[:, 0:1]; dy = ob[..., 1] - ego[:, 1:2]
    px = c.unsqueeze(1) * dx + s.unsqueeze(1) * dy; py = -s.unsqueeze(1) * dx + c.unsqueeze(1) * dy
    dyaw = ob[..., 2] - yaw.unsqueeze(1)
    toks['obj'] = torch.cat([(px / mdl.SC).unsqueeze(-1), (py / mdl.SC).unsqueeze(-1), torch.cos(dyaw).unsqueeze(-1), torch.sin(dyaw).unsqueeze(-1),
                             (ob[..., 3:5] / 5.0), F.one_hot(ob[..., 5].long(), 7).float(), (ob[..., 6:7] / 10.0)], -1)
    pad['obj'] = b['obj_m'] < 0.5
    return toks, pad


def _base_tokens(b, M, sig_range):
    import maps
    import torch
    bb = dict(b); bb['cmd'] = b['cmd'].clamp(max=2).long(); bb['own'] = b['own'].clamp(max=2).long()
    if M['sig_pos'].shape[0] == 0:   # no signals in these scenarios: one dummy far-away padded token
        M = dict(M); M['sig_pos'] = torch.full((1, 2), 1e4); M['sig_head'] = torch.zeros(1); M['sig_left'] = torch.zeros(1)
        bb['sigcol'] = torch.zeros(b['ego'].shape[0], 1, dtype=torch.long)
    return maps.build_tokens_g(bb, M, sig_range=sig_range)


def map_tensors_s(mp):
    import torch
    lp, lt, lm = lane_chunks_s(mp)
    return dict(lane_pts=torch.tensor(lp), lane_type=torch.nn.functional.one_hot(torch.tensor(lt), 3).float(), route_mask=torch.tensor(lm),
                sig_pos=torch.zeros((0, 2)), sig_head=torch.zeros(0), sig_left=torch.zeros(0))


def batch_s(w, M, max_obj=None):
    import torch
    o = sample_s(w, max_obj)
    b = {k: torch.as_tensor(np.asarray(o[k])).unsqueeze(0).float() for k in ('ego', 'cars', 'car_m', 'peds', 'ped_m', 'objs', 'obj_m')}
    b['stopd'] = torch.tensor([o['stopd']], dtype=torch.float32); b['cmd'] = torch.tensor([int(o['cmd'])]); b['own'] = torch.tensor([int(o['own'])])
    b['lane_route'] = M['route_mask'][w.route.id].unsqueeze(0)
    return b
