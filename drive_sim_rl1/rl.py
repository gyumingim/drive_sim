"""rl1 simulator side (python 3.13 cpu): scenario mix, RL driver (frozen r2 plan + learned speed offset), one-episode rollout with reward.
Action: every DEC=4 sim steps (0.4 s) the policy picks u (m/s, clipped +-3); r2's plan is re-timed along its own polyline:
target arc length of waypoint i (t_i = 0.5 i s) = max(0, L_i + u t_i). If r2's plan is a hold (< 1 m) the route centreline ahead is used as
the path. u = 0 -> r2's plan unchanged. Only in normal driving (SWorld mode 'drive' and no turn-around pending); otherwise r2 drives alone.
Reward (per sim step, summed per decision): +0.02 per m of route progress; -4 at a stop-sign / red-light violation; small jerk penalty
-0.001*min(|jerk|,30)*dt. Terminal: completed ok +3; at-fault collision -8; non-fault collision 0; off-route -4; timeout -2."""
import math, time
import numpy as np
import torch
import sim, scen, maps, gen_g, student_s
import rl_head

DEC = 4
T8 = 0.5 * np.arange(1, 9)
# scenario mix (training-range layouts only, held=False; 'map' = procedural signalised training maps maps.random_map, held-out params excluded)
MIX = [('uns', 0.42), ('uns_aw', 0.13), ('map', 0.15), ('obs', 0.06), ('rot', 0.07), ('clo', 0.05), ('aly', 0.07), ('sch', 0.05)]
R_PROG, R_STOP, R_OK, R_FAULT, R_UNAV, R_OFF, R_TO, R_JERK = 0.02, -4.0, 3.0, -8.0, 0.0, -4.0, -2.0, 0.001


def src_of(seed):
    u = np.random.default_rng(seed + 31_337).uniform()
    c = np.cumsum([p for _, p in MIX])
    return MIX[int(np.searchsorted(c, u * c[-1]))][0]


def make_world(src, seed):
    if src == 'map':
        mp = maps.random_map(seed)
        return maps.GWorld(mp, seed, dart=0.0, pmix=gen_g.PMIX, defensive=True)
    old = scen.UNS_CTRL13
    scen.UNS_CTRL13 = 'allstop' if src == 'uns_aw' else ''
    try:
        mp = scen.BUILDERS['uns' if src == 'uns_aw' else src](seed, held=False)
        w = scen.SWorld(mp, seed)
    finally:
        scen.UNS_CTRL13 = old
    return w


def eligible(w):
    return getattr(w, 'mode', 'drive') == 'drive' and not getattr(w, 'turn_pending', False)


def plan_h(net, w):
    """Exactly Student.forward (plan) + the plan head's LayerNorm output of the ego summary token."""
    with torch.no_grad():
        toks, pad = student_s.tokens_world(net, w)
        xs, ms = [], []
        for k in net.keys:
            xs.append(net.emb[k](toks[k]) + net.type_emb[k]); ms.append(pad[k])
        h = net.enc(torch.cat(xs, 1), src_key_padding_mask=torch.cat(ms, 1))[:, 0]
        plan = net.head(h).view(-1, 8, 2) * 10.0
        f = net.head[0](h)
    return plan[0].numpy().astype(np.float64), f[0].numpy().astype(np.float32)


def apply_u(wps, u, w):
    if u == 0.0:
        return wps
    pts = np.vstack([[0.0, 0.0], wps]); cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    tgt = np.maximum(0.0, cum[1:] + u * T8)
    if cum[-1] < 1.0:   # hold plan -> route centreline ahead
        e = w.ego; d = np.linspace(0.5, max(2.0, float(tgt.max()) + 2.0), 24)
        P = sim.to_ego(np.asarray(w.route.pos(e['s'] + d)), e['x'], e['y'], e['yaw'])
        path = np.vstack([[0.0, 0.0], P])
    else:
        dvec = pts[-1] - pts[-2] if np.linalg.norm(pts[-1] - pts[-2]) > 1e-3 else np.array([1.0, 0.0])
        path = np.vstack([pts, pts[-1] + 60.0 * dvec / np.linalg.norm(dvec)])
    pc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    return np.stack([np.interp(tgt, pc, path[:, 0]), np.interp(tgt, pc, path[:, 1])], 1)


class Driver:
    """mode: 'det' (mean), 'sample' (N(mu, std)), 'still' (zero plan), 'r2' (no head), 'noise' (u ~ N(0, 1) random policy)."""
    def __init__(self, net, head, mode='det', rng=None, record=False):
        self.net, self.head, self.mode, self.rng, self.record = net, head, mode, rng, record
        self.u = 0.0; self.last = -999; self.dec = []

    def plan(self, w):
        if self.mode == 'still':
            return np.zeros((8, 2))
        wps, f = plan_h(self.net, w)
        if self.mode == 'r2' or not eligible(w):
            self.u = 0.0; self.last = -999
            return wps
        if w.step_i - self.last >= DEC:
            pts = np.vstack([[0.0, 0.0], wps]); cum = np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
            x = np.concatenate([f, [w.ego['v'] / 10.0, cum[-1] / 10.0, cum[0] / 5.0]]).astype(np.float32)
            if self.mode == 'noise':
                mu, sd = 0.0, 1.0
            else:
                with torch.no_grad():
                    mu = float(self.head.mu(torch.from_numpy(x)[None])[0]); sd = float(self.head.std())
            u = mu + sd * float(self.rng.normal()) if self.mode in ('sample', 'noise') else mu
            lp = -0.5 * ((u - mu) / sd) ** 2 - math.log(sd) - 0.5 * math.log(2 * math.pi)
            self.u = float(np.clip(u, -rl_head.UMAX, rl_head.UMAX)); self.last = w.step_i
            if self.record:
                self.dec.append(dict(x=x, u=u, lp=lp, mu=mu, tf=w.step_i / float(maps_max_steps(w)), r=0.0))
        return apply_u(wps, self.u, w)


def maps_max_steps(w):
    return w.mp.max_steps


def stop_count(w):
    return w.ev.get('stop_viol', 0) + w.ev.get('red', 0)


def outcome(m):
    if m['collision_car'] or m['collision_ped']:
        return 'fault' if m.get('coll_fault') else 'unavoid'
    if m['off_route']:
        return 'off'
    if m.get('stop_viol', 0) or m.get('red', 0):
        return 'red'
    if m['timeout'] or not m['completed']:
        return 'timeout'
    return 'ok'


TERM = dict(ok=R_OK, fault=R_FAULT, unavoid=R_UNAV, off=R_OFF, red=0.0, timeout=R_TO)   # red: penalised at the event (R_STOP)


def episode(net, head, src, seed, mode, rng=None, record=False, expert=False):
    sim.DEADZONE = 0.5
    t0 = time.time()
    w = make_world(src, seed)
    drv = Driver(net, head, mode, rng, record)
    ret = 0.0; pre = 0.0; vprev = w.ego['v']; aprev = 0.0; still = 0
    while True:
        if expert:
            wps = maps.expert_plan_g(w) if isinstance(w, maps.GWorld) else scen.expert_plan_s(w)
        else:
            wps = drv.plan(w)
        s0, r0, m0, sc0 = w.ego['s'], w.route, getattr(w, 'mode', 'drive'), stop_count(w)
        done = w.step(wps)
        r = 0.0
        if w.route is r0 and getattr(w, 'mode', 'drive') == 'drive' and m0 == 'drive':
            r += R_PROG * max(0.0, w.ego['s'] - s0)
        if stop_count(w) > sc0:
            r += R_STOP
        a = (w.ego['v'] - vprev) / sim.DT; j = abs(a - aprev) / sim.DT; vprev, aprev = w.ego['v'], a
        r -= R_JERK * min(j, 30.0) * sim.DT
        still += abs(w.ego['v']) < 0.3
        if done:
            m = w.metrics(); out = outcome(m); r += TERM[out]
        ret += r
        if drv.dec:
            drv.dec[-1]['r'] += r
        else:
            pre += r
        if done:
            break
    res = dict(src=src, seed=seed, out=out, ret=round(ret, 4), steps=int(m['steps']), still_frac=round(still / max(1, m['steps']), 3),
               avg_speed=round(float(m['avg_speed']), 3), progress=round(float(m['progress']), 3), sec=round(time.time() - t0, 1), n_dec=len(drv.dec))
    if record:
        D = drv.dec
        res['traj'] = dict(x=np.stack([d['x'] for d in D]) if D else np.zeros((0, rl_head.FEAT), np.float32),
                           u=np.array([d['u'] for d in D], np.float32), lp=np.array([d['lp'] for d in D], np.float32),
                           mu=np.array([d['mu'] for d in D], np.float32), tf=np.array([d['tf'] for d in D], np.float32),
                           r=np.array([d['r'] for d in D], np.float32))
        res['pre_r'] = pre
    return res


_net = None; _head = None


def _init(ckpt):
    global _net
    torch.set_num_threads(1)
    from model import load_student
    _net = load_student(ckpt)
    _net.rl = None


def job(a):
    """a = (src, seed, mode, head_state or None, record, expert, rng_seed)"""
    global _head
    src, seed, mode, hs, record, expert, rs = a
    if hs is not None:
        if _head is None:
            _head = rl_head.RLHead()
        _head.load_state_dict(hs)
    try:
        return episode(_net, _head, src, seed, mode, np.random.default_rng(rs), record, expert)
    except Exception as e:
        import traceback
        return dict(src=src, seed=seed, error=repr(e)[:300], trace=traceback.format_exc()[-1200:])
