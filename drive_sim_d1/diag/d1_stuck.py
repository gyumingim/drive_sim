"""Stuck-state probe: drive EVAL-R2 rot seeds with d1_base_s11 until step 300; at that state compare the plan length (m to the last waypoint)
of the expert label, base_s11, base_s10, r2_s4 (r2 without ext columns), and base_s11 with ext zeroed. -> diag/stuck.json"""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch, scen, sim, student_s, sets_e1
from model import load_student

torch.set_num_threads(4); sim.DEADZONE = 0.5
N = {n: load_student(f) for n, f in [('base_s11', 'data/d1_base_s11.pt'), ('base_s10', 'data/d1_base_s10.pt'), ('r2_s4', '../drive_sim_r2/data/r2_s4.pt')]}


def plen(w):
    return float(np.linalg.norm(w[-1]))


def probe(net, w, zero=False):
    with torch.no_grad():
        tk, pd = student_s.tokens_world(net, w)
        if zero:
            tk['car'][..., -5:] = 0; tk['ego'][..., -2:] = 0
        return plen(net(tk, pd).numpy()[0])


SL = {s[0]: s for s in sets_e1.EVAL_R2}
rows = []
for sl, seed in [('rot_h', 4030000000 + k) for k in (0, 2, 3, 4, 6, 10, 18, 21, 35)]:
    mp = scen.BUILDERS['rot'](seed, held=SL[sl][6]); w = scen.SWorld(mp, seed)
    for t in range(300):
        if w.step(student_s.plan_s(N['base_s11'], w)):
            break
    r = dict(seed=seed, step=w.step_i, ego_v=round(w.ego['v'], 2), expert=round(plen(scen.expert_plan_s(w)), 2))
    for n, net in N.items():
        r[n] = round(probe(net, w), 2)
    r['base_s11_extzero'] = round(probe(N['base_s11'], w, True), 2)
    ce = None
    import d1world
    ids = d1world.car_ids(w); ce, ee = d1world.ext_feats(w, ids); m = ids >= 0
    r['n_cars'] = int(m.sum()); r['ext_blink_cols_mean'] = ce[m, :3].mean(0).round(2).tolist() if m.any() else None; r['ego_ext'] = ee.tolist()
    rows.append(r); print(r, flush=True)
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), note='plan length in m (last waypoint distance) at the base_s11 stuck state, step 300', rows=rows),
          open('diag/stuck.json', 'w', encoding='utf-8'), indent=1)
