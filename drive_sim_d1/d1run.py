"""d1 shared episode runner (scenario families incl. 'uny'), used by the distractor test, mining scan and the NPC-diverse eval.
run_ep(fam, seed, held, ctrl, ckpt, pmix=None, dis=None, eps=0.0, probe=False, record_plans=False)
  ckpt ''  -> expert drives.  eps > 0 -> ego start moved eps m along its heading (chaos / noise-floor run).
  probe    -> (student, dis world) per step also the plan with distractor tokens hidden and the plan with N(0, 0.1 m) noise on the other
              (non-distractor) perceived agents/objects -> input-sensitivity deltas (max waypoint distance, m).
Outcome = scen_eval.outcome (ok / fault / unavoid / red / timeout / off)."""
import math, os, time
import numpy as np
import sim, scen, scen_eval
import d1world

_nets = {}


def net_of(ck):
    if ck not in _nets:
        import torch
        from model import load_student
        torch.set_num_threads(1); _nets[ck] = load_student(ck)
    return _nets[ck]


def _noisy(w, g, sd=0.1):
    pc, pp, po, st = w.perc_cars, w.perc_peds, w.perc_obj, w.statics
    w.perc_cars = [dict(c, p=c['p'] + g.normal(0, sd, 2)) for c in pc if not c.get('dis')] + [c for c in pc if c.get('dis')]
    w.perc_peds = [dict(p, p=p['p'] + g.normal(0, sd, 2)) for p in pp]
    w.statics = [dict(o, p=o['p'] + g.normal(0, sd, 2)) if (i in po and not o.get('dis')) else o for i, o in enumerate(st)]

    def restore():
        w.perc_cars, w.perc_peds, w.statics = pc, pp, st
    return restore


def run_ep(fam, seed, held, ctrl, ckpt, pmix=None, dis=None, eps=0.0, probe=False, record_plans=False):
    sim.DEADZONE = 0.5; t0 = time.time()
    w = d1world.make_world(fam, seed, held=held, ctrl=ctrl, pmix=pmix, dis=dis)
    if eps:
        e = w.ego; e['x'] += eps * math.cos(e['yaw']); e['y'] += eps * math.sin(e['yaw']); w.perceive()
    net = None
    if ckpt:
        import student_s
        net = net_of(ckpt)
    plans = []; dd, df, near = [], [], []; g = np.random.default_rng(int(seed) % (2 ** 31) + 77)
    while True:
        if net is not None:
            wps = student_s.plan_s(net, w)
            if probe:
                rs = w.hide_distractors(); q = student_s.plan_s(net, w); rs()
                rs = _noisy(w, g); f = student_s.plan_s(net, w); rs()
                dd.append(float(np.linalg.norm(wps - q, axis=1).max())); df.append(float(np.linalg.norm(wps - f, axis=1).max()))
                nd = scen.nav_cmd(w)[1]; near.append(int(w.mode == 'drive' and -1.5 < nd < 25))
        else:
            wps = scen.expert_plan_s(w)
        if record_plans:
            plans.append(np.asarray(wps, np.float32))
        if w.step(wps):
            break
    m = w.metrics()
    row = dict(fam=fam, seed=int(seed), held=held, ctrl=ctrl, out=scen_eval.outcome(m), m={k: float(m[k]) for k in scen_eval.KEYS + ['coll_fault'] if k in m},
               tags=list(w.mp.tags), sec=round(time.time() - t0, 1), n_dis=getattr(w, 'n_dis', None),
               events=[x for x in w.events if x['type'] not in ('note',)][-2:])
    if probe:
        row['probe'] = dict(dd=np.round(dd, 3).tolist(), df=np.round(df, 3).tolist(), near=near)
    if record_plans:
        row['plans'] = plans
    return row


def mcnemar(a, b):
    """exact two-sided McNemar p for discordant counts a, b."""
    from math import comb
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
