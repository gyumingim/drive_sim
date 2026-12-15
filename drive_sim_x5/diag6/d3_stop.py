"""cycle-6 diag: how does the student violate the stop sign? Run from drive_sim_x/: python ../drive_sim_x5/diag6/d3_stop.py CKPT seeds...
Per episode: for the stop zone, min |v| while the front is in the legal window [line-3, line+1], seconds with |v|<0.25 there,
and where the slowest point of the whole approach was (front - line). Expert on the same seed for reference."""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import scen, sim, student_s
from model import load_student
ck = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
torch.set_num_threads(1); net = load_student(ck); sim.DEADZONE = 0.5
out = []
for sd in seeds:
    for who in ('student', 'expert'):
        mp = scen.BUILDERS['uns'](sd, held=True); w = scen.SWorld(mp, sd); tr = []
        while True:
            wps = student_s.plan_s(net, w) if who == 'student' else scen.expert_plan_s(w)
            z = next((z for z in w.route.zones if z.get('stop')), None)
            if z is not None and w.mode == 'drive':
                tr.append((w.ego['s'] + scen.HL - z['line'], w.ego['v'], w.t))
            if w.step(wps): break
        tr = np.array(tr); m = w.metrics()
        if len(tr) == 0: out.append(dict(seed=sd, who=who, note='no stop zone')); continue
        ap = tr[(tr[:, 0] > -25) & (tr[:, 0] < 1.0)]; win = ap[(ap[:, 0] >= -3.0)]
        i = int(np.argmin(np.abs(ap[:, 1]))) if len(ap) else -1
        row = dict(seed=sd, who=who, tags=mp.tags[1:], stop_viol=m['stop_viol'], completed=m['completed'], coll=m['collision_car'],
                   win_min_v=round(float(np.abs(win[:, 1]).min()), 2) if len(win) else None, win_sec_below_025=round(float((np.abs(win[:, 1]) < 0.25).sum() * sim.DT), 1) if len(win) else 0,
                   win_sec=round(len(win) * sim.DT, 1), approach_min_v=round(float(abs(ap[i, 1])), 2) if i >= 0 else None, approach_min_v_at=round(float(ap[i, 0]), 1) if i >= 0 else None,
                   sec_below_025_before_window=round(float(((np.abs(ap[:, 1]) < 0.25) & (ap[:, 0] < -3.0)).sum() * sim.DT), 1))
        out.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'd3_stop_' + os.path.basename(ck).replace('.pt', '') + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
