"""RCA part 3: counterfactual input tests on 'stuck WAIT' frames + red-light stop position (analysis only).
Usage (from drive_sim/): python analysis/rca3.py"""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import sim
from model import Student, build_tokens, obs_to_batch, stop_dist, load_student, observe_for

torch.set_num_threads(1)
TAG = os.environ.get('RCA_TAG', 'r1'); CKPT = os.environ.get('RCA_CKPT', 'data/student_r1.pt')
net = load_student(CKPT)
rca2 = json.load(open(f'analysis/rca2_{TAG}.json', encoding='utf-8'))


def plen(w):
    p = np.vstack([[0, 0], w]); return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def predict(o, sd, mod=None):
    o = {k: np.array(v, copy=True) for k, v in o.items()}
    if mod: mod(o)
    b = obs_to_batch(o, sd)
    with torch.no_grad():
        toks, pad = build_tokens(b, route_feat=net.route_feat, sig_range=net.view + 20); return net(toks, pad)[0].numpy().astype(np.float64)


def cf_seed(seed):
    w = sim.World(seed); r = w.route; res = []; opp = (r.a + 2) % 4
    while True:
        o = observe_for(net, w); sd = stop_dist(r.id, w.ego['s'])
        stu = predict(o, sd); exp = sim.expert_plan(w)
        if w.ego['v'] < 0.5 and plen(exp) > 6 and plen(stu) < 3 and w.step_i % 5 == 0:
            def fast(o_): o_['ego'][3] = 2.0
            def noped(o_): o_['ped_m'][:] = 0
            def noonc(o_):   # drop cars whose heading is roughly opposite to ego (oncoming)
                d = np.abs((o_['cars'][:, 2] - o_['ego'][2] + np.pi) % (2 * np.pi) - np.pi)
                o_['car_m'][d > 2.5] = 0
            def allcars(o_): o_['car_m'][:] = 0
            res.append(dict(t=w.step_i, base=round(plen(stu), 2), exp=round(plen(exp), 2),
                            v_to_2=round(plen(predict(o, sd, fast)), 2), no_peds=round(plen(predict(o, sd, noped)), 2),
                            no_oncoming=round(plen(predict(o, sd, noonc)), 2), no_cars=round(plen(predict(o, sd, allcars)), 2),
                            n_peds=int(o['ped_m'].sum())))
        if w.step(stu):
            break
    return res


def red_stops(seeds, driver):
    """Resting front position relative to the stop line (stopd, + = before the line) while own light is red."""
    out = []
    for sd_ in seeds:
        w = sim.World(sd_); r = w.route
        while True:
            if driver == 'student':
                o = observe_for(net, w); plan = predict(o, stop_dist(r.id, w.ego['s']))
            else:
                plan = sim.expert_plan(w)
            L = w.lights()
            sdist = stop_dist(r.id, w.ego['s'])
            if w.ego['v'] < 0.05 and w.route_color(r, L) == sim.RED and -3 < sdist < 3 and w.step_i % 10 == 0:
                out.append(sdist)
            if w.step(plan):
                break
    return out


if __name__ == '__main__':
    t0 = time.time()
    stuck = [r['seed'] for r in rca2['per_seed'] if any('stuck WAIT' in c_ for c_ in r['causes'])]
    cf = {}
    for sd in stuck:
        rows = cf_seed(sd)
        flip = lambda k: sum(x[k] > 6 for x in rows)
        cf[sd] = dict(frames=len(rows), flips_to_go=dict(v_to_2=flip('v_to_2'), no_peds=flip('no_peds'), no_oncoming=flip('no_oncoming'), no_cars=flip('no_cars')),
                      frames_with_peds=sum(x['n_peds'] > 0 for x in rows), sample=rows[:6])
        print(sd, cf[sd]['frames'], cf[sd]['flips_to_go'], 'peds', cf[sd]['frames_with_peds'], flush=True)
    seeds = list(range(100000, 100040))
    rs_s, rs_e = red_stops(seeds, 'student'), red_stops(seeds, 'expert')
    q = lambda a: dict(n=len(a), mean=round(float(np.mean(a)), 3), p10=round(float(np.percentile(a, 10)), 3), min=round(float(np.min(a)), 3),
                       share_past_line=round(float(np.mean(np.array(a) < 0)), 3)) if a else None
    red = dict(seeds='100000-100039', student=q(rs_s), expert=q(rs_e), note='stopd = stop line minus front (m); violation fires when front passes line+1 m (stopd < -1) on red')
    print(json.dumps(red))
    tot = {k: sum(v['flips_to_go'][k] for v in cf.values()) for k in ('v_to_2', 'no_peds', 'no_oncoming', 'no_cars')}
    nfr = sum(v['frames'] for v in cf.values())
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ckpt=CKPT, stuck_seeds=stuck, counterfactual=cf,
                   counterfactual_totals=dict(frames=nfr, **tot), red_stop_position=red, seconds=round(time.time() - t0, 1)),
              open(f'analysis/rca3_{TAG}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('totals', nfr, tot, 'done', round(time.time() - t0, 1))
