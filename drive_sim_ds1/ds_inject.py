"""ds1: driving-IRRELEVANT distractors ('ghosts') injected into EVAL-R2 worlds (opt-in; nothing changes unless install() is called
with a condition other than 'clean').

Design (decisions.md 2):
  * Ghosts live in their own lists (w._ds). They are NOT in w.cars / w.peds -> NPC cars, pedestrians, spawning, collisions and the
    scorer never see them; the world RNG is never touched (ghosts use their own rng seeded by (world seed, type)).
  * The EGO perceives them through the same perception model as real agents: 90 m range, line of sight blocked by REAL cars (and in
    scenario worlds by occluding statics), 1 s constant-velocity track memory. They are appended to w.perc_cars / w.perc_peds after the
    original perception ran, so the student AND the expert see them.
  * Ghosts never occlude anything (they are not occluders) -> relevant agents are perceived exactly as without ghosts.
  * Placement keeps them away from every lane / ego path / crosswalk (thresholds below); ghost cars carry a dummy route with no
    crossings / zones, so right-of-way logic ignores them (as it ignores any car that is not on a conflicting path).
Types: car = cars driving AWAY from the junction on exit lanes that the ego never uses (after the route's last junction / conflict);
       ped = pedestrians strolling back and forth parallel to a road, off the road, away from crosswalks;
       park = parked cars (car tokens, speed 0) off the road beside the junction area;
       obj  = static objects off the road (cone / barrier / parked-car object), scenario worlds only (signal maps have no object tokens).
"""
import math
import os
import numpy as np
import sim
import scen
import maps

TYPES = ['car', 'ped', 'park', 'obj']
TCODE = dict(car=11, ped=22, park=33, obj=44)
COND_TYPES = {'clean': [], 'D-car': ['car'], 'D-ped': ['ped'], 'D-park': ['park'], 'D-obj': ['obj'], 'D-all': list(TYPES)}
SALT = 20261215
# thresholds (decisions.md 2.2)
CAR_LANE_EGO = 6.0      # ghost-car tail: every point >= 6 m from every ego path
PARK_LANE = 4.5         # parked car / object centre >= 4.5 m from every lane centreline (all routes)
PED_LANE = 4.0          # ghost ped stretch (incl. 5 m extension at both ends) >= 4 m from every lane centreline
EGO_PATH = 6.5          # park / ped / obj >= 6.5 m from every ego path
CW_ALONG, CW_ACROSS = 4.0, 6.0   # keep out of [crosswalk half + 4 m] x [6 m] around every crosswalk
STATIC_GAP = 1.0        # no overlap with real statics (buildings, walls, curbs, parked cars): rect distance >= 1 m
N_PARK, N_PED, N_OBJ, MAX_CARS_ALIVE = 3, 3, 3, 4
CAR_RATE = 0.10         # departing-ghost spawn rate per eligible exit lane (1/s)
GID0 = 10_000_000

COND = 'clean'
CF_EVERY = 2            # counterfactual (ghosts removed) plan every k-th step while a ghost is perceived
CUR = None              # last world created in this process (for the per-run diagnostics)


class DummyRoute:
    """Route stub for ghost cars: no crossings, no zones, no lane id -> right-of-way logic skips it."""
    crossings = []
    zones = None
    lane = None
    turn = 1
    id = -77
    marks = {}

    def next_crossing(self, s):
        return None


DR = DummyRoute()


# ---------------------------------------------------------------- geometry helpers
def _pts_dist(Q, P):
    """min distance from each point of Q (n,2) to point set P (m,2) (chunked)."""
    Q = np.atleast_2d(Q); out = np.full(len(Q), np.inf)
    for i in range(0, len(P), 4000):
        d = np.sqrt(((Q[:, None, :] - P[None, i:i + 4000, :]) ** 2).sum(-1)).min(1)
        out = np.minimum(out, d)
    return out


def _rect_d(q, o):
    """distance from point q to a static rectangle o (0 inside)."""
    c, s = math.cos(o['yaw']), math.sin(o['yaw'])
    dx, dy = q[0] - o['p'][0], q[1] - o['p'][1]
    lx, ly = abs(c * dx + s * dy) - o['L'] / 2, abs(-s * dx + c * dy) - o['W'] / 2
    return math.hypot(max(lx, 0), max(ly, 0))


def _geom(w):
    """lanes: all drivable centrelines; ego: ego path points; cws: (c, along, half); statics; tails (pts, head) for ghost cars."""
    if isinstance(w, scen.SWorld):
        mp = w.mp
        lanes = np.vstack([P.pts[::2] for P in mp.paths] + [np.asarray(L, float) for L, _ in mp.lanes])
        eg = mp.ego; eids = [eg[k] for k in ('route', 'bypass', 'alt', 'ret') if isinstance(eg.get(k), (int, np.integer))]
        ego = np.vstack([mp.paths[i].pts for i in eids])
        cws = [(np.asarray(c['c'], float), np.asarray(c['along'], float), float(c['half'])) for c in mp.crosswalks]
        statics = [o for o in w.statics if not o.get('ghost')]
        npc = sorted({pid for sp in mp.spawns for pid in sp['routes']})
        tails = []
        for pid in npc:
            P = mp.paths[pid]
            if pid in eids:
                continue
            a1 = 0.0
            for Q in mp.paths:
                if Q is not P:
                    for k in mp.conf(P, Q):
                        a1 = max(a1, k['a1'])
            tails.append((P, a1 + 5.0))
    else:
        mp = w.mp
        lanes = np.vstack([r.pts[::2] for r in mp.routes])
        ego = w.route.pts
        cws = []
        for a in mp.A:
            c, p, half = w.cw(a); cws.append((np.asarray(c, float), np.asarray(p, float), float(half)))
        statics = []
        tails = [(r, r.crossings[-1]['s_box1'] + 4.0) for r in mp.routes]
    from scipy.spatial import cKDTree
    T = []; seen = []
    for P, s0 in tails:   # cut at the first point closer than CAR_LANE_EGO to an ego path; dedupe shared exit lanes
        i0 = int(s0 / sim.RES)
        if i0 >= P.n - 10:
            continue
        pts = P.pts[i0:]; d = cKDTree(ego).query(pts[::2])[0]
        bad = np.where(d < CAR_LANE_EGO)[0]
        if len(bad):
            if bad[0] == 0:
                continue
            pts = pts[:bad[0] * 2]
        if len(pts) * sim.RES < 20.0:
            continue
        key = pts[-1]
        if any(np.linalg.norm(key - k) < 1.0 and np.linalg.norm(pts[0] - k0) < 3.0 for k, k0 in seen):
            continue
        seen.append((key, pts[0]))
        hd = np.arctan2(np.gradient(pts[:, 1]), np.gradient(pts[:, 0]))
        T.append((pts, hd))
    from scipy.spatial import cKDTree
    return dict(lanes=lanes, ego=ego, cws=cws, statics=statics, tails=T, lt=cKDTree(lanes), et=cKDTree(ego))


def _cw_bad(q, cws):
    for c, al, half in cws:
        r = np.asarray(q) - c; n = np.array([-al[1], al[0]])
        if abs(r @ al) < half + CW_ALONG and abs(r @ n) < CW_ACROSS:
            return True
    return False


def _ok_pts(Q, G, lane_min, half=2.5):
    """all points Q (n,2) valid: >= lane_min from every lane centreline, >= EGO_PATH from every ego path, outside crosswalk zones,
    >= STATIC_GAP + half from every real static (building / wall / curb / parked car / sign)."""
    Q = np.atleast_2d(Q)
    if G['lt'].query(Q)[0].min() < lane_min or G['et'].query(Q)[0].min() < EGO_PATH:
        return False
    if any(_cw_bad(q, G['cws']) for q in Q):
        return False
    return all(_rect_d(q, o) >= STATIC_GAP + half for o in G['statics'] for q in Q)


def _lane_head(q, G, w):
    """heading of the nearest drivable route point (for parked-car / pedestrian alignment)."""
    best = None
    paths = w.mp.paths if isinstance(w, scen.SWorld) else w.mp.routes
    for P in paths:
        d = np.linalg.norm(P.pts[::2] - q, axis=1); i = int(np.argmin(d))
        if best is None or d[i] < best[0]:
            best = (d[i], float(P.head[min(2 * i, P.n - 1)]))
    return best[1]


def _candidates(w, G, rng, n, lat_lo, lat_hi, lane_min, stretch=0.0, tries=400):
    """n points beside the ego's path (random arc position on the ego route, random side, lateral lat_lo..lat_hi m)."""
    ego = G['ego']; out = []
    eg = w.route
    s_lo = max(0.0, w.ego['s'] - 20.0); s_hi = min(eg.length - 1.0, eg.s_goal + 20.0)
    for _ in range(tries):
        if len(out) >= n:
            break
        s = rng.uniform(s_lo, s_hi); side = 1.0 if rng.uniform() < 0.5 else -1.0; lat = rng.uniform(lat_lo, lat_hi)
        p = eg.pos(s); h = float(eg.heading(s)); q = p + side * lat * np.array([-math.sin(h), math.cos(h)])
        hd = _lane_head(q, G, w) if rng.uniform() < 0.8 else float(rng.uniform(-math.pi, math.pi))
        if stretch > 0:
            u = np.array([math.cos(hd), math.sin(hd)])
            ts = np.arange(-stretch / 2 - 5.0, stretch / 2 + 5.01, 1.0)
            if not _ok_pts(q[None] + ts[:, None] * u[None], G, lane_min, half=0.5):
                continue
        elif not _ok_pts(q, G, lane_min):
            continue
        if any(np.linalg.norm(q - o[0]) < 6.0 for o in out):
            continue
        out.append((q, hd))
    return out


# ---------------------------------------------------------------- ghost state
def setup(w, types):
    G = _geom(w)
    D = dict(types=types, G=G, cars=[], peds=[], park=[], obj_idx=[], next=GID0, trk_c={}, trk_p={},
             st=dict(steps=0, seen_steps=0, seen_sum=0, seen_by={t: 0 for t in TYPES}, min_ego_d=99.0, overlap_car=0, overlap_ped=0,
                     drop_car=0, drop_ped=0, drop_obj=0, cf_n=0, cf_sum=0.0, cf_max=0.0, cf_big=0, cf_dlen=0.0, cf_all=[],
                     n_tails=len(G['tails']), trimmed_car=0, trimmed_ped=0, n_park=0, n_ped=0, n_obj=0, car_spawned=0))
    w._ds = D; D['t_adv'] = w.t
    rngs = {t: np.random.default_rng([int(w.seed) % (2 ** 63), TCODE[t], SALT]) for t in TYPES}
    D['rng'] = rngs
    if 'park' in types:
        for q, hd in _candidates(w, G, rngs['park'], N_PARK, 6.5, 16.0, PARK_LANE):
            D['park'].append(dict(id=_nid(D), p=q, yaw=hd if rngs['park'].uniform() < 0.5 else hd + math.pi, v=0.0))
        D['st']['n_park'] = len(D['park'])
    if 'ped' in types:
        for q, hd in _candidates(w, G, rngs['ped'], N_PED, 5.5, 14.0, PED_LANE, stretch=16.0):
            g = rngs['ped']
            D['peds'].append(dict(id=_nid(D), c=q, u=np.array([math.cos(hd), math.sin(hd)]), L=16.0, sp=float(g.uniform(1.1, 1.5)), ph=float(g.uniform(0, 32.0))))
        D['st']['n_ped'] = len(D['peds'])
    if 'obj' in types and isinstance(w, scen.SWorld):
        g = rngs['obj']
        for q, hd in _candidates(w, G, g, N_OBJ, 6.0, 15.0, PARK_LANE):
            k = ['cone', 'barrier', 'car'][int(g.integers(3))]
            L, W, h = dict(cone=(0.4, 0.4, 0.8), barrier=(0.4, 1.6, 1.1), car=(4.5, 1.9, 1.5))[k]
            w.statics.append(dict(kind=k, p=np.asarray(q, float), yaw=float(hd), L=L, W=W, block=False, occl=False, val=0.0, h=h, ghost=True))
            D['obj_idx'].append(len(w.statics) - 1)
        D['st']['n_obj'] = len(D['obj_idx'])
    if 'car' in types:
        g = rngs['car']
        for k, (pts, hd) in enumerate(G['tails']):
            u = g.uniform(size=2)
            if u[0] < 0.6:
                _spawn_car(w, D, k, float(u[1]) * (len(pts) - 1) * sim.RES)
    _ghost_perceive(w)


def _nid(D):
    D['next'] += 1
    return D['next']


def _real_xy(w):
    return np.array([[c['p'][0], c['p'][1]] for c in w.cars]) if w.cars else np.zeros((0, 2))


def _spawn_car(w, D, k, s):
    pts, hd = D['G']['tails'][k]
    if len(D['cars']) >= MAX_CARS_ALIVE:
        return
    i = int(min(len(pts) - 1, s / sim.RES)); p = pts[i]
    R = _real_xy(w)
    if len(R):   # no real car on the same exit lane within 12 m (cars on the adjacent inbound lane do not matter)
        fw = np.array([math.cos(hd[i]), math.sin(hd[i])]); rel = R - p
        if np.any((np.abs(rel @ fw) < 12.0) & (np.abs(rel @ np.array([-fw[1], fw[0]])) < 1.8)):
            return
    if any(np.linalg.norm(c['p'] - p) < 15.0 for c in D['cars']):
        return
    g = D['rng']['car']
    D['cars'].append(dict(id=_nid(D), k=k, s=s, v=float(g.uniform(6, 9)), vd=float(g.uniform(9, 11)), p=p.copy(), yaw=float(hd[i])))
    D['st']['car_spawned'] += 1


def _advance(w):
    """move ghosts to the world time w.t (called right after the world stepped, before perception)."""
    D = w._ds; dt = sim.DT
    if 'car' in D['types']:
        R = _real_xy(w); Rv = [c['v'] for c in w.cars]
        keep = []
        for c in D['cars']:
            pts, hd = D['G']['tails'][c['k']]
            a = 1.5 if c['v'] < c['vd'] else 0.0
            if len(R):   # follow a real car ahead on the same exit lane (ghost reacts to real, never the other way round)
                fw = np.array([math.cos(c['yaw']), math.sin(c['yaw'])]); rel = R - c['p']
                lon = rel @ fw; lat = np.abs(rel @ np.array([-fw[1], fw[0]]))
                m = (lon > 0) & (lon < 25) & (lat < 1.6)
                if m.any():
                    j = int(np.argmin(np.where(m, lon, 1e9)))
                    gap = lon[j] - sim.CAR_L
                    a = sim.idm(c['v'], c['vd'], [(gap, Rv[j], 2.0)])
            c['v'] = max(0.0, c['v'] + a * dt); c['s'] += c['v'] * dt
            i = int(c['s'] / sim.RES)
            if i >= len(pts) - 1:
                continue
            c['p'] = pts[i]; c['yaw'] = float(hd[i]); keep.append(c)
        D['cars'] = keep
        g = D['rng']['car']; u = g.uniform(size=max(1, len(D['G']['tails'])))
        for k in range(len(D['G']['tails'])):
            if u[k] < CAR_RATE * dt:
                _spawn_car(w, D, k, 0.0)


def _ped_state(pd, t):
    per = 2 * pd['L'] / pd['sp']; x = ((t + pd['ph']) % per) / per
    if x < 0.5:
        return pd['c'] + (-pd['L'] / 2 + 2 * x * pd['L']) * pd['u'], pd['u'] * pd['sp']
    return pd['c'] + (pd['L'] / 2 - 2 * (x - 0.5) * pd['L']) * pd['u'], -pd['u'] * pd['sp']


def _occ_rows(w, ex, ey):
    rows = [(c['p'][0], c['p'][1], c['yaw'], sim.CAR_L / 2 - 0.05, sim.CAR_W / 2 - 0.05) for c in w.cars]
    if isinstance(w, scen.SWorld):
        for o in w.statics:
            if o['occl'] and not o.get('ghost'):
                rows.append((o['p'][0], o['p'][1], o['yaw'], o['L'] / 2 - 0.02, o['W'] / 2 - 0.02))
    return np.array(rows) if rows else np.zeros((0, 5))


def _los(ex, ey, T, occ):
    if len(occ) == 0:
        return np.ones(len(T), bool)
    return sim.los_clear(ex, ey, np.asarray(T, float), occ[:, :2], occ[:, 2], hl=occ[:, 3], hw=occ[:, 4])


def _ghost_perceive(w):
    """Same perception rules as the real agents (range, LOS vs real cars + occluding statics, 1 s memory); appended to perc lists."""
    D = w._ds; e = w.ego; ex, ey, t = e['x'], e['y'], w.t; R = sim.PERC_RANGE
    occ = _occ_rows(w, ex, ey)
    od = np.hypot(occ[:, 0] - ex, occ[:, 1] - ey) if len(occ) else np.zeros(0)
    gcars = [dict(c, typ='car') for c in D['cars']] + [dict(c, typ='park') for c in D['park']]
    for c in gcars:
        dc = math.hypot(c['p'][0] - ex, c['p'][1] - ey)
        if dc >= R:
            continue
        fw = np.array([math.cos(c['yaw']), math.sin(c['yaw'])]); lf = np.array([-fw[1], fw[0]])
        cor = np.array([c['p'] + a * sim.CAR_L / 2 * fw + b * sim.CAR_W / 2 * lf for a in (1, -1) for b in (1, -1)])
        ac = math.atan2(c['p'][1] - ey, c['p'][0] - ex)
        rel = sim.wrap(np.arctan2(cor[:, 1] - ey, cor[:, 0] - ex) - ac)
        T = np.stack([c['p'], cor[int(np.argmin(rel))], cor[int(np.argmax(rel))]])
        sel = od < dc + 3
        if _los(ex, ey, T, occ[sel]).any():
            D['trk_c'][c['id']] = dict(id=c['id'], p=np.array(c['p'], float).copy(), yaw=c['yaw'], v=c['v'], t=t, typ=c['typ'])
    for pd in D['peds']:
        p, vel = _ped_state(pd, t)
        dp = math.hypot(p[0] - ex, p[1] - ey)
        if dp >= R:
            continue
        ray = np.array([p[0] - ex, p[1] - ey]) / max(dp, 1e-6); n = np.array([-ray[1], ray[0]])
        T = np.stack([p, p + 0.3 * n, p - 0.3 * n])
        sel = od < dp + 3
        if _los(ex, ey, T, occ[sel]).any():
            D['trk_p'][pd['id']] = dict(id=pd['id'], p=p.copy(), vel=vel.copy(), t=t)
    D['trk_c'] = {k: v for k, v in D['trk_c'].items() if t - v['t'] <= sim.MEMORY_S + 1e-6}
    D['trk_p'] = {k: v for k, v in D['trk_p'].items() if t - v['t'] <= sim.MEMORY_S + 1e-6}
    D['real_perc'] = (list(w.perc_cars), list(w.perc_peds))
    gc = []
    for v in D['trk_c'].values():
        dt = t - v['t']; p = v['p'] + v['v'] * dt * np.array([math.cos(v['yaw']), math.sin(v['yaw'])])
        gc.append(dict(id=v['id'], p=p, yaw=v['yaw'], v=v['v'], r=DR, s=0.0, vis=1 if dt < 1e-6 else 2, ghost=v['typ']))
    gp = [dict(id=v['id'], p=v['p'] + v['vel'] * (t - v['t']), vel=v['vel'], vis=1 if t - v['t'] < 1e-6 else 2, ghost='ped') for v in D['trk_p'].values()]
    nc, npd = len(gc), len(gp)
    gc = _fit(w.perc_cars, gc, ex, ey, 90.0, 24); gp = _fit(w.perc_peds, gp, ex, ey, 60.0, 8)
    D['st']['trimmed_car'] += nc - len(gc); D['st']['trimmed_ped'] += npd - len(gp)
    w.perc_cars = list(w.perc_cars) + gc
    w.perc_peds = list(w.perc_peds) + gp
    _stats(w, gc, gp)


def _fit(real, ghost, ex, ey, rad, K):
    """ds1-c: ghosts only fill FREE slots of the student's nearest-first list (K within rad): drop the farthest ghosts (this step)
    until every real agent within rad is still among the K nearest. Ghosts outside rad are kept (never in the list)."""
    d = lambda c: math.hypot(c['p'][0] - ex, c['p'][1] - ey)
    dr = sorted(d(c) for c in real if d(c) < rad)
    if not dr:
        return ghost
    gin = sorted([c for c in ghost if d(c) < rad], key=d); gout = [c for c in ghost if d(c) >= rad]
    while gin and len(dr) + sum(d(c) < dr[-1] for c in gin) > K:
        gin.pop()
    return gin + gout


def _stats(w, gc, gp):
    D = w._ds; S = D['st']; e = w.ego; xy = np.array([e['x'], e['y']])
    gobj = [i for i in D['obj_idx'] if i in getattr(w, 'perc_obj', set())]
    n = len(gc) + len(gp) + len(gobj)
    S['steps'] += 1; S['seen_sum'] += n
    if n:
        S['seen_steps'] += 1
    for c in gc:
        S['seen_by'][c['ghost']] += 1
    S['seen_by']['ped'] += len(gp); S['seen_by']['obj'] += len(gobj)
    allg = [c['p'] for c in D['cars']] + [c['p'] for c in D['park']] + [_ped_state(p, w.t)[0] for p in D['peds']] + \
           [w.statics[i]['p'] for i in D['obj_idx']]
    if allg:
        S['min_ego_d'] = min(S['min_ego_d'], float(np.min(np.linalg.norm(np.array(allg) - xy, axis=1))))
    R = _real_xy(w)
    if len(R):
        gcar = [c['p'] for c in D['cars']] + [c['p'] for c in D['park']]
        if gcar and np.min(np.linalg.norm(np.array(gcar)[:, None] - R[None], axis=2)) < 3.0:
            S['overlap_car'] += 1
    RP = np.array([p['p'] for p in w.peds]) if w.peds else np.zeros((0, 2))
    gped = [_ped_state(p, w.t)[0] for p in D['peds']]
    if gped and (len(RP) or len(R)):
        Q = np.vstack([RP, R]) if len(RP) and len(R) else (RP if len(RP) else R)
        if np.min(np.linalg.norm(np.array(gped)[:, None] - Q[None], axis=2)) < 1.5:
            S['overlap_ped'] += 1
    # slot overflow: would a REAL agent be pushed out of the student's fixed-size lists (24 cars < 90 m, 8 peds < 60 m) by a ghost?
    rc, rp = D['real_perc']
    S['drop_car'] += int(_dropped(rc, gc, xy, 90.0, 24)); S['drop_ped'] += int(_dropped(rp, gp, xy, 60.0, 8))
    if gobj and hasattr(w, 'perc_obj'):
        nreal = len([i for i in w.perc_obj if i not in D['obj_idx']])
        if nreal < 40 < nreal + len(gobj):
            S['drop_obj'] += 1


def _dropped(real, ghost, xy, rad, K):
    dr = [float(np.hypot(c['p'][0] - xy[0], c['p'][1] - xy[1])) for c in real]; dr = [d for d in dr if d < rad]
    dg = [float(np.hypot(c['p'][0] - xy[0], c['p'][1] - xy[1])) for c in ghost]; dg = [d for d in dg if d < rad]
    if not dr or len(dr) > K or len(dr) + len(dg) <= K:   # more real agents than slots = not caused by ghosts
        return False
    fr = max(dr)
    return len(dr) + sum(d < fr for d in dg) > K


# ---------------------------------------------------------------- patches
_ORIG = {}


def _wrap_init(cls):
    f = cls.__init__

    def init(self, *a, **k):
        global CUR
        f(self, *a, **k)
        CUR = self
        if COND_TYPES[COND]:
            setup(self, COND_TYPES[COND])
    cls.__init__ = init


def _wrap_perceive(cls):
    f = cls.perceive

    def perceive(self):
        f(self)
        if getattr(self, '_ds', None) is not None and self.ego is not None:
            if self._ds.get('t_adv', -1.0) < self.t - 1e-9:
                _advance(self); self._ds['t_adv'] = self.t
            _ghost_perceive(self)
    cls.perceive = perceive


class _NoGhost:
    """context: the same world state with every ghost removed from the ego's perception (counterfactual plan)."""

    def __init__(self, w):
        self.w = w

    def __enter__(self):
        w = self.w; D = w._ds
        self.saved = (w.perc_cars, w.perc_peds, getattr(w, 'perc_obj', None))
        w.perc_cars, w.perc_peds = list(D['real_perc'][0]), list(D['real_perc'][1])
        if self.saved[2] is not None:
            w.perc_obj = {i for i in self.saved[2] if i not in D['obj_idx']}

    def __exit__(self, *a):
        w = self.w
        w.perc_cars, w.perc_peds = self.saved[0], self.saved[1]
        if self.saved[2] is not None:
            w.perc_obj = self.saved[2]


def _cf(w, plan_fn, *args):
    wp = plan_fn(*args)
    D = getattr(w, '_ds', None)
    if D is None or w.step_i % CF_EVERY:
        return wp
    n = len(w.perc_cars) + len(w.perc_peds) - len(D['real_perc'][0]) - len(D['real_perc'][1]) + \
        len([i for i in D['obj_idx'] if i in getattr(w, 'perc_obj', set())])
    if n <= 0:
        return wp
    with _NoGhost(w):
        wc = plan_fn(*args)
    d = np.linalg.norm(np.asarray(wp) - np.asarray(wc), axis=1)
    S = D['st']; m = float(d.mean())
    S['cf_n'] += 1; S['cf_sum'] += m; S['cf_max'] = max(S['cf_max'], float(d.max()))
    S['cf_big'] += int(d.max() > 0.5)
    S['cf_dlen'] += float(np.linalg.norm(wp[-1]) - np.linalg.norm(wc[-1]))
    return wp


def install(cond, cf_every=2):
    """Patch world classes and planners (call once per process, BEFORE worlds are built)."""
    global COND, CF_EVERY
    assert cond in COND_TYPES, cond
    COND, CF_EVERY = cond, cf_every
    if _ORIG:
        return
    import student_s
    _ORIG.update(plan_s=student_s.plan_s, exp_s=scen.expert_plan_s, exp_g=maps.expert_plan_g)
    for cls in (scen.SWorld, maps.GWorld):
        _wrap_init(cls); _wrap_perceive(cls)
    student_s.plan_s = lambda net, w: _cf(w, _ORIG['plan_s'], net, w)
    scen.expert_plan_s = lambda w: _cf(w, _ORIG['exp_s'], w)
    maps.expert_plan_g = lambda w: _cf(w, _ORIG['exp_g'], w)


def run_stats():
    w = CUR
    if w is None or getattr(w, '_ds', None) is None:
        return None
    S = dict(w._ds['st']); S.pop('cf_all', None)
    S['seen_frac'] = round(S['seen_steps'] / max(1, S['steps']), 4); S['seen_mean'] = round(S['seen_sum'] / max(1, S['steps']), 3)
    S['cf_mean'] = round(S['cf_sum'] / max(1, S['cf_n']), 5); S['cf_dlen_mean'] = round(S['cf_dlen'] / max(1, S['cf_n']), 5)
    S['min_ego_d'] = round(S['min_ego_d'], 2); S['cf_sum'] = round(S['cf_sum'], 5); S['cf_dlen'] = round(S['cf_dlen'], 5); S['cf_max'] = round(S['cf_max'], 4)
    return S
