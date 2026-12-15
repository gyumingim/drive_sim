"""d2 M2: PDM-Closed-style safety-check fallback, inference-only wrapper. USES PRIVILEGED GROUND TRUTH (all NPC cars / pedestrians /
static objects of the sim world, their true current pose and speed, the true light state and stop-sign status) -> an upper-bound-style
'what if we had a perfect checker' result, NOT a deployable policy as such.

Every control step:
  candidates = single-head: [plan, stop]; multi-modal (d2_model.StudentMM): all K modes by score (desc) + stop.
  'stop' = brake at 4 m/s^2 along the geometry of the top candidate (straight ahead if it is shorter).
  Each candidate is densified to 0.1 s and checked over the first H_CHECK = 2.0 s against:
    - collision: ego 3 circles vs. other cars' 3 circles (radius sum 1.9 + 0.1) / pedestrians (1.3 + 0.1) / blocking static objects,
      others moved by a CONSTANT-VELOCITY forecast of their true state. Counted only where the ego would be at fault
      (ego speed >= 0.5 m/s and the other car is not straight behind) - same rule as the sim's fault judgement.
    - drivable area: |lateral offset| from the ego route > 3.0 m (sim ends the episode at 3.5 m) at 0.5/1.0/1.5/2.0 s (drive mode only).
    - stop line: crossing (stop line + 1 m) while the own light is RED, or crossing a stop-sign line not yet satisfied.
  Pick = the highest-scored candidate with no violation; if none is clean -> the one whose first violation is latest (ties: score).
  Turn-around maneuver mode ('man') is not filtered.
Install: env D2_PATCH=m2 (filter) or D2_PATCH=probe (no filter, probe only) before student_s is imported (see student_s.py bottom).
Per-process stats (interventions, closed-loop creep probe) -> logs/m2stats/<D2_TAG>_<pid>.json."""
import json, math, os, time
import numpy as np
import torch
import sim, scen
import model as mdl

H_CHECK, DT_C, STOP_DEC = 2.0, 0.1, 4.0
R_CAR, R_PED, LAT_MAX = 1.9 + 0.1, 1.3 + 0.1, 3.0
TS = np.arange(1, int(round(H_CHECK / DT_C)) + 1) * DT_C        # 0.1 .. 2.0
STATS = dict(calls=0, filtered=0, replaced=0, stop_used=0, none_safe=0, man_skip=0, viol_top=dict(col=0, off=0, stop=0),
             zone_steps=0, zone_v_hist=[0] * 8, zone_plen_hist=[0] * 8)
V_BINS = [0.05, 0.3, 0.6, 1.0, 1.5, 3.0, 6.0]      # zone speed histogram edges (m/s)
P_BINS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]     # zone executed-plan length histogram edges (m over 4 s)
_last_flush = [0.0]
_last_w = [None]


def stop_traj(top, v):
    """(8,2) waypoints braking at STOP_DEC from speed v along the polyline of `top` (ego frame)."""
    v = max(float(v), 0.0); t = 0.5 * np.arange(1, 9); tst = v / STOP_DEC
    s = np.where(t < tst, v * t - 0.5 * STOP_DEC * t * t, v * v / (2 * STOP_DEC))
    pts = np.vstack([[0.0, 0.0], top]); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    out = np.zeros((8, 2))
    for k, sk in enumerate(s):
        if cum[-1] > 0.5 and sk <= cum[-1]:
            out[k] = [np.interp(sk, cum, pts[:, 0]), np.interp(sk, cum, pts[:, 1])]
        elif cum[-1] > 0.5:
            u = (pts[-1] - pts[-2]) / max(seg[-1], 1e-6); out[k] = pts[-1] + u * (sk - cum[-1])
        else:
            out[k] = [sk, 0.0]
    return out


def densify(c):
    """(C,8,2) ego-frame waypoints at 0.5 s -> (C,len(TS),2) at 0.1 s (linear, from the origin at t=0)."""
    tw = np.r_[0.0, 0.5 * np.arange(1, 9)]; P = np.concatenate([np.zeros((len(c), 1, 2)), c], 1)
    return np.stack([np.stack([np.interp(TS, tw, P[i, :, 0]), np.interp(TS, tw, P[i, :, 1])], -1) for i in range(len(c))])


def check(w, cands):
    """cands (C,8,2) ego frame -> first violation time (C,) (inf = clean) and kind list."""
    e = w.ego; ex, ey, eyaw = e['x'], e['y'], e['yaw']; c0, s0 = math.cos(eyaw), math.sin(eyaw)
    D = densify(cands)                                                     # (C,T,2)
    Wx = ex + c0 * D[..., 0] - s0 * D[..., 1]; Wy = ey + s0 * D[..., 0] + c0 * D[..., 1]
    P = np.concatenate([np.zeros((len(D), 1, 2)), D], 1)
    dP = np.diff(P, axis=1); spd = np.linalg.norm(dP, axis=-1) / DT_C        # (C,T)
    hd = np.arctan2(dP[..., 1], dP[..., 0])                                  # heading in the ego frame
    hd[:, 0] = np.where(spd[:, 0] < 0.2, 0.0, hd[:, 0])
    for k in range(1, hd.shape[1]):                                         # keep the last heading when (almost) still
        hd[:, k] = np.where(spd[:, k] < 0.2, hd[:, k - 1], hd[:, k])
    yaw = eyaw + hd                                                         # world heading
    off = np.array([-1.4, 0.0, 1.4])
    EC = np.stack([Wx[..., None] + np.cos(yaw)[..., None] * off, Wy[..., None] + np.sin(yaw)[..., None] * off], -1)   # (C,T,3,2)
    C_, T_ = Wx.shape
    tfirst = np.full(C_, np.inf); kinds = [''] * C_
    fault_ok = spd >= 0.5
    # cars (ground truth, constant velocity)
    for car in w.cars:
        p = np.asarray(car['p'], float)
        if math.hypot(p[0] - ex, p[1] - ey) > 60:
            continue
        cy, v = float(car['yaw']), float(car['v'])
        cx_ = p[0] + v * math.cos(cy) * TS; cyy = p[1] + v * math.sin(cy) * TS        # (T,)
        OC = np.stack([cx_[:, None] + math.cos(cy) * off, cyy[:, None] + math.sin(cy) * off], -1)   # (T,3,2)
        d = np.linalg.norm(EC[:, :, :, None, :] - OC[None, :, None, :, :], axis=-1).min(axis=(2, 3))   # (C,T)
        # rear rule: other car behind the ego (in the ego heading at that time) and same direction -> not ego fault
        rx = (cx_[None] - Wx) * np.cos(yaw) + (cyy[None] - Wy) * np.sin(yaw)
        rear = (rx < -1.5) & (np.cos(cy - yaw) > 0.765)
        hit = (d < R_CAR) & fault_ok & ~rear
        _first(hit, tfirst, kinds, 'col')
    for pd in w.peds:
        p = np.asarray(pd['p'], float); vel = np.asarray(pd['vel'], float)
        if math.hypot(p[0] - ex, p[1] - ey) > 40:
            continue
        px = p[0] + vel[0] * TS; py = p[1] + vel[1] * TS
        d = np.linalg.norm(EC - np.stack([px, py], -1)[None, :, None, :], axis=-1).min(-1)
        _first((d < R_PED) & fault_ok, tfirst, kinds, 'col')
    for o in getattr(w, 'statics', []) or []:
        if not o.get('block') or math.hypot(o['p'][0] - ex, o['p'][1] - ey) > 30 + max(o['L'], o['W']):
            continue
        rd = scen.rect_dist(EC.reshape(-1, 2), o['p'][0], o['p'][1], o['yaw'], o['L'] / 2, o['W'] / 2).reshape(C_, T_, 3).min(-1)
        _first(rd < scen.HW - 0.02, tfirst, kinds, 'col')
    # drivable area (route lateral offset), drive mode only
    if getattr(w, 'mode', 'drive') == 'drive':
        r = w.route; nom = None
        if isinstance(w, scen.SWorld) and r is not w.route0 and getattr(r, 'marks', {}).get('nominal') is not None:
            nom = w.mp.paths[r.marks['nominal']]
        cum = np.cumsum(np.linalg.norm(dP, axis=-1), 1)
        for k in (4, 9, 14, 19):
            lat = np.zeros(C_)
            for i in range(C_):
                xy = np.array([Wx[i, k], Wy[i, k]]); _, l1 = r.project(xy, e['s'] + cum[i, k]); l1 = abs(l1)
                if nom is not None and l1 > LAT_MAX:
                    _, l0 = nom.project(xy, e['s'] + cum[i, k]); l1 = min(l1, abs(l0))
                lat[i] = l1
            bad = np.zeros((C_, T_), bool); bad[:, k] = lat > LAT_MAX
            _first(bad, tfirst, kinds, 'off')
        # stop lines: progress along the route ~ path length of the candidate
        front0 = e['s'] + sim.CAR_L / 2; prog = front0 + cum                       # (C,T)
        lines = []
        if isinstance(w, scen.SWorld):
            for z in r.zones:
                if z.get('stop') and (0, z['key']) not in w.stopped_ok:
                    lines.append(z['line'])
        else:
            lights = w.lights()
            if hasattr(r, 'crossings'):
                for x in r.crossings:
                    if w.xcolor(x, lights) == sim.RED:
                        lines.append(x['s_stop'])
            elif hasattr(r, 's_stop') and w.route_color(r, lights) == sim.RED:
                lines.append(r.s_stop)
        for ln in lines:
            if front0 < ln + 1.0:
                _first(prog >= ln + 1.0, tfirst, kinds, 'stop')
    return tfirst, kinds


def _first(hit, tfirst, kinds, kind):
    any_ = hit.any(1)
    if not any_.any():
        return
    t = np.where(any_, TS[np.argmax(hit, 1)], np.inf)
    for i in np.where(t < tfirst)[0]:
        tfirst[i] = t[i]; kinds[i] = kind


def select(w, cands, scores):
    """cands (C,8,2) in score order (index 0 = the model's own pick); last = stop. returns index, info."""
    tf, kinds = check(w, cands)
    clean = np.where(~np.isfinite(tf))[0]
    if len(clean):
        return int(clean[0]), dict(tf=tf, kinds=kinds, none_safe=False)
    return int(np.argmax(tf)), dict(tf=tf, kinds=kinds, none_safe=True)   # argmax returns the first (highest-scored) among ties


def _probe(w, toks, plan):
    """closed-loop creep probe: in the stop-line zone (-1.5 < stopd < 3 m) record ego speed and executed-plan length."""
    sd = float(toks['ego'][0, 0, 5]) * mdl.SC
    if getattr(w, 'mode', 'drive') != 'drive' or not (-1.5 < sd < 3.0):
        return
    v = abs(float(w.ego['v'])); pl = float(np.linalg.norm(np.diff(np.vstack([[0, 0], plan]), axis=0), axis=1).sum())
    STATS['zone_steps'] += 1
    STATS['zone_v_hist'][int(np.searchsorted(V_BINS, v))] += 1
    STATS['zone_plen_hist'][int(np.searchsorted(P_BINS, pl))] += 1


def _flush(force=False):
    if not force and time.time() - _last_flush[0] < 20:
        return
    _last_flush[0] = time.time()
    d = os.environ.get('D2_STATS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'm2stats'))
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, f"{os.environ.get('D2_TAG', 'x')}_{os.getpid()}.json")
    json.dump(dict(STATS, tag=os.environ.get('D2_TAG', ''), mode=os.environ.get('D2_PATCH', ''), pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'),
                   v_bins=V_BINS, p_bins=P_BINS), open(fn + '.tmp', 'w'))
    os.replace(fn + '.tmp', fn)   # atomic: readers never see a partial file


def make_plan_s(tokens_world, use_filter):
    def plan_s(net, w):
        with torch.no_grad():
            toks, pad = tokens_world(net, w)
            if getattr(net, 'mm', 0):
                traj, logit = net.modes(toks, pad)
                o = torch.argsort(logit[0], descending=True)
                cands = traj[0, o].numpy().astype(np.float64); scores = logit[0, o].numpy()
            else:
                cands = net(toks, pad)[0].numpy().astype(np.float64)[None]; scores = np.zeros(1)
        plan = cands[0]
        STATS['calls'] += 1
        if use_filter:
            if getattr(w, 'mode', 'drive') != 'drive':
                STATS['man_skip'] += 1
            else:
                allc = np.concatenate([cands, stop_traj(cands[0], w.ego['v'])[None]], 0)
                i, info = select(w, allc, scores)
                STATS['filtered'] += 1
                if np.isfinite(info['tf'][0]):
                    STATS['viol_top'][info['kinds'][0]] += 1
                if i != 0:
                    STATS['replaced'] += 1
                if i == len(allc) - 1:
                    STATS['stop_used'] += 1
                if info['none_safe']:
                    STATS['none_safe'] += 1
                plan = allc[i]
        _probe(w, toks, plan)
        _flush(force=id(w) != _last_w[0])   # new episode -> flush (pool workers are terminated without atexit)
        _last_w[0] = id(w)
        return plan
    return plan_s


def install(mode):
    """mode 'm2' (filter) or 'probe' (no filter). Replaces student_s.plan_s (used by every eval path after patch_planners)."""
    import student_s
    if getattr(student_s, '_d2_installed', None):
        return
    student_s.plan_s = make_plan_s(student_s.tokens_world, mode == 'm2')
    student_s._d2_installed = mode
    import atexit
    atexit.register(lambda: _flush(True))
