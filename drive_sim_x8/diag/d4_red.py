"""Trace one closed-loop student episode after the turn-around: s, v, stopd, line distance (python diag/d4_red.py CKPT SEED [expert])"""
import sys, os, json, numpy as np
sys.path.insert(0, os.getcwd())
import sim, scen, student_s
from model import load_student
sim.DEADZONE = 0.5
ck, seed = sys.argv[1], int(sys.argv[2])
net = load_student(ck) if ck != 'expert' else None
mp = scen.build_clo(seed); w = scen.SWorld(mp, seed); turned = False
while True:
    ws = scen.expert_plan_s(w) if net is None else student_s.plan_s(net, w)
    if turned and w.step_i % 5 == 0:
        cmd, sd = scen.nav_cmd(w); z = w.route.zones[0]
        print(w.step_i, 'mode', w.mode, 's %.1f v %.2f stopd %.2f front-line %.2f ok %s' % (w.ego['s'], w.ego['v'], sd, w.ego['s'] + scen.HL - z['line'], (0, z['key']) in w.stopped_ok), 'exp_plen %.2f' % np.linalg.norm(np.diff(np.vstack([[0,0],scen.expert_plan_s(w)]),axis=0),axis=1).sum(), 'stu_plen %.2f' % np.linalg.norm(np.diff(np.vstack([[0,0],ws]),axis=0),axis=1).sum())
    m0 = w.mode
    done = w.step(ws)
    if m0 == 'man' and w.mode == 'drive':
        turned = True; print('turn done at', w.step_i, 's', round(w.ego['s'], 1), 'line', w.route.zones[0]['line'], 'commit', w.route.zones[0]['commit'])
    if done or (turned and w.ev['stop_viol']):
        print('end', w.step_i, w.ev); break
