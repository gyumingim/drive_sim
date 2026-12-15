"""Trace the student around a contact: python diag/trace_stu.py CKPT HELD SEED T0"""
import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, sim, scen, student_s, torch
from model import load_student
sys.path.insert(0, 'diag'); from c9_diag import slack, phase, deviation, plen
ck, held, seed, T0 = sys.argv[1], bool(int(sys.argv[2])), int(sys.argv[3]), int(sys.argv[4])
sim.DEADZONE = 0.5; torch.set_num_threads(1); net = load_student(ck)
w = scen.SWorld(scen.build_clo(seed, held=held), seed)
while True:
    ws = student_s.plan_s(net, w)
    if w.step_i >= T0:
        we = scen.expert_plan_s(w); e = w.ego; sc = e.get('steer_cmd', 0.0); st, ac, dn = w.control(ws); e['steer_cmd'] = sc
        xm = w._xm; nv = scen.man_nav(w)
        print(w.step_i, phase(w), 'seg', xm['i'] if xm else '-', 'v', round(e['v'], 2), 'stu ps', round(plen(ws), 2), 'dirn', dn, 'acc', round(ac, 2), 'exp pe', round(plen(we), 2),
              'slack', round(slack(w, e['x'], e['y'], e['yaw'])[0], 2), 'dev', deviation(w) and round(deviation(w), 2), 'nav', np.round(nv, 2).tolist())
    if w.step(ws): print(w.events[-1]); break
