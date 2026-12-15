"""Trace the expert after taking over from a student state: python diag/trace_take.py CKPT HELD SEED T"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, sim, scen, student_s, torch
from model import load_student
sys.path.insert(0, 'diag'); from c9_diag import slack, phase, deviation, plen
ck, held, seed, T = sys.argv[1], bool(int(sys.argv[2])), int(sys.argv[3]), int(sys.argv[4])
sim.DEADZONE = 0.5; torch.set_num_threads(1); net = load_student(ck)
w = scen.SWorld(scen.build_clo(seed, held=held), seed)
while w.step_i < T: w.step(student_s.plan_s(net, w))
fr = w.mp.ego['frame']; print('frame', fr)
import math
def road(w):
    o = np.asarray(fr['o']); c, s_ = math.cos(fr['th']), math.sin(fr['th']); d = np.array([w.ego['x'], w.ego['y']]) - o
    return round(d[0]*c+d[1]*s_,2), round(-d[0]*s_+d[1]*c,2), round(math.degrees(sim.wrap(w.ego['yaw']-fr['th'])),1)
xm = w._xm; print('segs', [(len(p), d) for p, d in xm['segs']], 'i', xm['i'], 'k', xm['k'])
while True:
    we = scen.expert_plan_s(w); i0 = w._xm['i'] if w._xm else -1; ns = len(w._xm['segs']) if w._xm else 0
    done = w.step(we)
    s, j = slack(w, w.ego['x'], w.ego['y'], w.ego['yaw'])
    if w.step_i % 3 == 0 or done or s < 0.3:
        print(w.step_i, phase(w), 'seg', i0, '/', ns, [d for _, d in w._xm['segs']] if w._xm else '', 'v', round(w.ego['v'],2), 'st', round(w.ego['steer'],2), 'road', road(w), 'slack', round(s,3), w.statics[j]['kind'] if j is not None else '', 'pe', round(plen(we),2), 'dev', deviation(w) and round(deviation(w),2))
    if done: print(w.events[-2:]); break
