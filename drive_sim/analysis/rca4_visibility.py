"""RCA part 4: at the wrong-GO commit frames, which oncoming cars made the expert yield, and were they visible
to the student (observe(): 16 nearest cars within 60 m)? Usage: python analysis/rca4_visibility.py"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, sim
from model import Student, build_tokens, obs_to_batch, stop_dist, load_student, observe_for, load_student, observe_for
torch.set_num_threads(1)
TAG = os.environ.get('RCA_TAG', 'r1'); CKPT = os.environ.get('RCA_CKPT', 'data/student_r1.pt')
net = load_student(CKPT)
rca2 = json.load(open(f'analysis/rca2_{TAG}.json', encoding='utf-8'))
out = []
for r in rca2['per_seed']:
    if not any('wrong GO' in c_ for c_ in r['causes']): continue
    w = sim.World(r['seed']); R = w.route; ct = r['decision_info']['commit_t']; rows = []
    while True:
        o = observe_for(net, w); b = obs_to_batch(o, stop_dist(R.id, w.ego['s']))
        with torch.no_grad():
            tk, pd = build_tokens(b, route_feat=net.route_feat, sig_range=net.view + 20); stu = net(tk, pd)[0].numpy().astype(np.float64)
        if ct - 15 <= w.step_i <= ct and w.step_i % 3 == 0:
            xy = np.array([w.ego['x'], w.ego['y']]); opp = (R.a + 2) % 4; seen = o['cars'][o['car_m'] > 0][:, :2]
            onc = []
            for q in w.cars:
                if q['r'].a != opp or q['r'].turn == 0: continue
                d = float(np.linalg.norm(q['p'] - xy)); vis = bool(len(seen) and np.min(np.linalg.norm(seen - q['p'], axis=1)) < 0.05)
                eta = (q['r'].s_box0 - q['s']) / max(q['v'], 0.5)
                onc.append(dict(d=round(d, 1), v=round(q['v'], 1), eta_s=round(eta, 1), visible=vis))
            rows.append(dict(t=w.step_i, busy=w._oncoming_busy(R, 0, w.lights()[opp][0]), oncoming=sorted(onc, key=lambda x: x['d'])[:4]))
        if w.step(stu): break
    out.append(dict(seed=r['seed'], commit_t=ct, frames=rows))
    print(r['seed'], json.dumps(rows[-3:]))
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), results=out), open(f'analysis/rca4_visibility_{TAG}.json', 'w'), indent=1)
