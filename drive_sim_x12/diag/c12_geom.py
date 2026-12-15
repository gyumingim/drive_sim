"""print the collision geometry for a student episode: python diag/c12_geom.py CKPT SEED"""
import sys, os, math; sys.path.insert(0, os.getcwd())
import numpy as np, sim, scen, student_s, torch
from model import load_student
sim.DEADZONE = 0.5; torch.set_num_threads(1); net = load_student(sys.argv[1]); seed = int(sys.argv[2])
w = scen.SWorld(scen.build_uns(seed, held=True), seed)
hist = []
while True:
    a = student_s.plan_s(net, w); e = w.ego
    near = sorted(w.cars, key=lambda c: math.hypot(c['p'][0]-e['x'], c['p'][1]-e['y']))[:2]
    hist.append((w.step_i, round(e['v'],2), round(float(np.linalg.norm(a[-1])),1), [(c['r'].name, round(c['v'],1), round(math.hypot(c['p'][0]-e['x'], c['p'][1]-e['y']),1),
        round(math.degrees(sim.wrap(math.atan2(c['p'][1]-e['y'], c['p'][0]-e['x'])-e['yaw']))), round(math.degrees(sim.wrap(c['yaw']-e['yaw']))), c['id'] in [p['id'] for p in w.perc_cars]) for c in near]))
    if w.step(a): break
for h in hist[-40::4]: print(h)
print(w.events[-2:])
