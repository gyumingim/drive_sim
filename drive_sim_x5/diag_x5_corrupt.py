# run from drive_sim_x (OLD planner): student s2 drives clo; at every man-mode step check whether the expert label is the
import os, sys; sys.path.insert(0, os.getcwd())
# join-only fallback (plan_turnaround returned 0 arcs while the heading is not yet reversed) = corrupted label.
import sys, math, numpy as np, scen, sim, student_s
from model import load_student
sim.DEADZONE = 0.5; net = load_student('data/student_s2.pt')
tot = bad = eps = 0; per = []
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    mp = scen.build_clo(seed, held=int(sys.argv[3]) if len(sys.argv) > 3 else False); w = scen.SWorld(mp, seed); n = b = 0
    while not w.done and w.step_i < 1500:
        if w.mode == 'man':
            scen.expert_plan_s(w); xm = w._xm; fr = mp.ego['frame']
            th = scen.wrap(w.ego['yaw'] - fr['th'])
            arcs = len(xm['segs']) - 1 - xm['i']   # remaining non-join segments
            n += 1; b += int(xm['i'] == len(xm['segs']) - 1 and abs(scen.wrap(th - math.pi)) > 0.5)
        if w.step(student_s.plan_s(net, w)): break
    if n: eps += 1; tot += n; bad += b; per.append((seed, n, b))
print('episodes in man', eps, 'man steps', tot, 'join-only label while not turned', bad, round(bad / max(tot, 1), 3), per)
