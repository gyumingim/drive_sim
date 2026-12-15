import sys, math, numpy as np, scen, sim
sim.DEADZONE = 0.5
from scen_eval import outcome
dy, dth = float(sys.argv[1]), float(sys.argv[2])
res = []
for seed in range(900050, 900100):
    mp = scen.build_clo(seed, held=True); w = scen.SWorld(mp, seed); done_push = False; th0 = mp.ego['frame']['th']
    while not w.done:
        wps = scen.expert_plan_s(w)
        if w.mode == 'man' and not done_push and w._xm is not None and w._xm['i'] == 1:
            # student-like overshoot at the first cusp: push toward the curb ahead (car-forward/left) and over-rotate
            e = w.ego; c, s = math.cos(e['yaw']), math.sin(e['yaw'])
            e['x'] += dy * c; e['y'] += dy * s; e['yaw'] += dth; done_push = True
            wps = scen.expert_plan_s(w)
        if w.step(wps) or w.step_i > 3000: break
    if w.mode == 'man' or done_push or w.rerouted is False:
        m = w.metrics(); res.append((seed, done_push, outcome(m), round(m['reverse_m'], 1)))
tu = [r for r in res if r[1]]
print('pushed', len(tu), 'ok', sum(r[2] == 'ok' for r in tu), [r for r in tu if r[2] != 'ok'])
