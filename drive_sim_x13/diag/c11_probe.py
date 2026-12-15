"""cyc11 probe: replay s9 on violation seeds (diag 71M) to the first step with d<1 m, |v|<0.4, zone not stopped; plan length under
edited inputs (sdone, stopd, v). python diag/c11_probe.py FAM SEEDS(comma) -> stdout + diag/c11_probe_FAM.json"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'diag'))
import sim, scen, student_s, model as mdl
from model import load_student
from c11_diag import cur_zone, plen
sim.DEADZONE = 0.5; torch.set_num_threads(4)
net = load_student('data/student_s9.pt')
fam = sys.argv[1]; out = []
def pl(toks, pad):
    with torch.no_grad():
        return plen(net(toks, pad)[0].numpy())
for seed in [int(s) for s in sys.argv[2].split(',')]:
    w = scen.SWorld(scen.BUILDERS[fam](seed, held=True), seed); hits = 0
    while not w.done:
        z = cur_zone(w)
        if z is not None and z.get('stop') and (0, z['key']) not in w.stopped_ok:
            d = z['line'] - (w.ego['s'] + scen.HL)
            if d < 1.0 and abs(w.ego['v']) < 0.4 and hits < 1:
                hits += 1
                toks, pad = student_s.tokens_world(net, w); base = toks['ego'].clone(); r = dict(seed=seed, d=round(d, 2), v=round(w.ego['v'], 3))
                r['ps'] = pl(toks, pad)
                for name, col, val in [('sdone1', 17, 1.0), ('v0', 0, 0.0), ('v0.1', 0, 0.01), ('v0.6', 0, 0.06),
                                       ('d-1', 5, (d - 1) / mdl.SC), ('d+1', 5, (d + 1) / mdl.SC), ('d+3', 5, (d + 3) / mdl.SC), ('d=0', 5, 0.0)]:
                    toks['ego'] = base.clone(); toks['ego'][0, 0, col] = val; r[name] = round(pl(toks, pad), 3)
                toks['ego'] = base.clone()
                # stop sign token removed
                ob = toks['obj'][0, :, 4 + 3] > 0.5; pad2 = dict(pad); pad2['obj'] = pad['obj'].clone(); pad2['obj'][0, ob] = True
                r['nosign'] = round(pl(toks, pad2), 3)
                r['pe'] = round(plen(scen.expert_plan_s(w)), 3)
                out.append(r); print(json.dumps(r), flush=True)
                break
        w.step(student_s.plan_s(net, w))
keys = [k for k in out[0] if k not in ('seed', 'd', 'v')] if out else []
print('MEAN', json.dumps({k: round(float(np.mean([r[k] for r in out])), 3) for k in keys}))
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), fam=fam, ckpt='data/student_s9.pt', rows=out), open(f'diag/c11_probe_{fam}.json', 'w'), indent=1)
