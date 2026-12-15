"""cyc13 self-test: (1) zero-init warm start == s10 plans; (2) online vs offline 'seconds stopped' agree on an episode
(online every step, offline on the every-2-step sample stream, like gen_s). python diag/c13_selftest.py"""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import sim, scen, student_s, stopage
from model import Student, load_student
torch.set_num_threads(2)
s10 = load_student('data/student_s10.pt')
cfg = dict(student_s.CFG); cfg['stopage'] = True
net = Student(**cfg); info = student_s.warm_start(net, 'data/student_s10.pt'); net.eval(); net.max_obj = s10.max_obj
print('warm start', json.dumps(info['partial']), 'reinit', info['reinit'])
res = {}
os.environ['UNS_CTRL13'] = 'allstop'; scen.UNS_CTRL13 = 'allstop'
for seed in (9_990_001, 9_990_002):
    w = scen.SWorld(scen.BUILDERS['uns'](seed, held=False), seed); sim.DEADZONE = 0.5
    w2 = scen.SWorld(scen.BUILDERS['uns'](seed, held=False), seed)
    maxd = 0.0; on_c, on_e, samp = [], [], []
    while True:
        p1 = student_s.plan_s(s10, w); p2 = student_s.plan_s(net, w2)
        maxd = max(maxd, float(np.abs(p1 - p2).max()))
        if w.step_i % 2 == 0:
            o = scen.sample_s(w); samp.append((o['cars'], o['car_m'], o['ego']))
            on_c.append(stopage.feats(w2._sa13)[0]); on_e.append(stopage.feats(w2._sa13)[1])
        d1 = w.step(p1); d2 = w2.step(p2)
        if d1 or d2:
            break
    C = np.stack([s[0] for s in samp]); M = np.stack([s[1] for s in samp]); E = np.stack([s[2] for s in samp])
    fc, fe = stopage.offline(C, M, E, np.zeros(len(C), np.int64))
    oc = np.stack(on_c); oe = np.array(on_e)
    res[seed] = dict(steps=w.step_i, max_plan_diff=maxd, out=scen.__name__ and w.metrics().get('completed'),
                     offline_vs_online_car_maxabs=float(np.abs(fc.astype(np.float32) - oc).max()), ego_maxabs=float(np.abs(fe.astype(np.float32) - oe).max()),
                     stopped_tokens=int((oc > 0).sum()), max_car_age_s=float(oc.max() * 10), max_ego_age_s=float(oe.max() * 10))
    print(seed, res[seed], flush=True)
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs='data/student_s10.pt, uns held=False allstop seeds 9990001-2', res={str(k): v for k, v in res.items()}),
          open('diag/c13_selftest.json', 'w'), indent=1)
