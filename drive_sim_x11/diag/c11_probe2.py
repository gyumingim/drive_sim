"""cyc11 probe 2: at stop-line states of s9 (violation seeds), compare plan length (sum of segment lengths = controller deadzone test)
with the farthest waypoint distance (max |wp|) and the end-point distance, for the student and the expert.
python diag/c11_probe2.py FAM SEEDS -> stdout"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'diag'))
import sim, scen, student_s
from model import load_student
from c11_diag import cur_zone, plen
sim.DEADZONE = 0.5; torch.set_num_threads(4)
net = load_student(sys.argv[3] if len(sys.argv) > 3 else 'data/student_s9.pt')
rows = []
for seed in [int(s) for s in sys.argv[2].split(',')]:
    w = scen.SWorld(scen.BUILDERS[sys.argv[1]](seed, held=True), seed)
    while not w.done:
        ws = student_s.plan_s(net, w)
        z = cur_zone(w)
        if z is not None and z.get('stop') and (0, z['key']) not in w.stopped_ok:
            d = z['line'] - (w.ego['s'] + scen.HL)
            if -1 < d < 1.5:
                we = scen.expert_plan_s(w)
                rows.append([d, abs(w.ego['v']), plen(ws), np.linalg.norm(ws, axis=1).max(), np.linalg.norm(ws[-1]), plen(we), np.linalg.norm(we, axis=1).max()])
        w.step(ws)
R = np.array(rows)
print('n', len(R), 'cols: d, |v|, student plen, student max|wp|, student |end|, expert plen, expert max|wp|')
for lo in (-1, -0.5, 0, 0.5, 1.0):
    b = (R[:, 0] >= lo) & (R[:, 0] < lo + 0.5)
    if b.any():
        print(lo, b.sum(), np.round(R[b].mean(0), 3).tolist())
