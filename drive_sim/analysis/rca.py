"""Root-cause analysis of student r1 failures (analysis only; no behaviour changes).
Replays the student closed loop on each failure seed (deterministic) and, at every step, also queries the
expert plan FROM THE STUDENT'S ACTUAL STATE (sim.expert_plan is a pure function of the world state).
Usage (from drive_sim/):  python analysis/rca.py
Writes analysis/rca_r1.json (per-step traces summary + per-seed verdicts)."""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import sim
from model import Student, build_tokens, obs_to_batch, stop_dist, load_student, observe_for, ROUTE_MASK, LANE_PTS, to_ego, MAX_LANES

torch.set_num_threads(1)  # match eval.py for bit-identical replays
TAG = os.environ.get('RCA_TAG', 'r1'); CKPT = os.environ.get('RCA_CKPT', 'data/student_r1.pt')
net = load_student(CKPT)
TURN = 'LSR'
COL = ['G', 'Y', 'R']


def plen(w):   # arc length of a waypoint plan (m), and implied mean speed over 4 s
    p = np.vstack([[0, 0], w]); return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def pocket_tokens_present(b, route_id):
    """Are this route's lane chunks among the 32 nearest chunks fed to the model?"""
    ego = b['ego'][0]; cth, sth = math.cos(float(ego[2])), math.sin(float(ego[2]))
    lp = to_ego(LANE_PTS, float(ego[0]), float(ego[1]), cth, sth)
    dmin = lp.norm(dim=-1).min(-1).values
    near = set(dmin.topk(MAX_LANES, largest=False).indices.tolist())
    mine = [j for j in range(LANE_PTS.shape[0]) if ROUTE_MASK[route_id, j] > 0 and float(dmin[j]) < 60]
    return all(j in near for j in mine), len(mine)


def replay(seed, driver='student'):
    w = sim.World(seed); r = w.route; T = []
    while True:
        o = observe_for(net, w); sd = stop_dist(r.id, w.ego['s'])
        b = obs_to_batch(o, sd)
        with torch.no_grad():
            toks, pad = build_tokens(b, route_feat=net.route_feat, sig_range=net.view + 20)
            stu = net(toks, pad)[0].numpy().astype(np.float64)
        exp = sim.expert_plan(w)
        L = w.lights(); col = w.route_color(r, L)
        _, lat = r.project(np.array([w.ego['x'], w.ego['y']]), w.ego['s'])
        tokok, nmine = pocket_tokens_present(b, r.id)
        own_tok_color = int(L[r.a][1 if r.turn == 0 else 0])
        # nearest other car + ped
        e = w.ego; xy = np.array([e['x'], e['y']])
        nc = min(w.cars, key=lambda q: np.linalg.norm(q['p'] - xy)) if w.cars else None
        T.append(dict(t=w.step_i, s=round(e['s'], 2), v=round(e['v'], 2), lat=round(float(lat), 3), stopd=round(sd, 2),
                      col=COL[col], stu_len=round(plen(stu), 2), exp_len=round(plen(exp), 2),
                      ade=round(float(np.linalg.norm(stu - exp, axis=1).mean()), 3),
                      stu_lat8=round(float(stu[7, 1]), 2), exp_lat8=round(float(exp[7, 1]), 2),
                      tok_route_ok=tokok, near_car=None if nc is None else dict(id=nc['id'], ap=nc['r'].a, turn=TURN[nc['r'].turn],
                      d=round(float(np.linalg.norm(nc['p'] - xy)), 1), v=round(nc['v'], 1)),
                      n_ped_near=int(sum(np.linalg.norm(p['p'] - xy) < 12 for p in w.peds))))
        if w.step(stu if driver == 'student' else exp):
            break
    return w, T


def verdict(seed, w, T):
    r = w.route; m = w.metrics(); ev = w.events
    out = dict(seed=seed, route=TURN[r.turn], approach=r.a, metrics={k: m[k] for k in ('collision_car', 'red', 'off_route', 'timeout', 'progress', 'steps')},
               events=ev)
    # region labels along the route
    pocket0 = r.s_box0 - (sim.POCKET + sim.TAPER) if r.turn == 0 else None
    def where(s):
        if s < r.s_stop - 0.5 - sim.CAR_L / 2: return 'approach'
        if s < r.s_box0: return 'at_stopline/crosswalk'
        if s < r.s_box1: return 'in_box'
        return 'exit'
    # --- hesitation / go-wait disagreement: student slow while expert-from-state says go, and vice versa
    stuck = [x for x in T if x['v'] < 0.5]
    hes = [x for x in stuck if x['exp_len'] > 6.0 and x['stu_len'] < 3.0]          # expert: go, student: wait
    mid = [x for x in T if 2.0 < x['stu_len'] < 0.7 * x['exp_len'] and x['exp_len'] > 8]   # in-between plans
    rush = [x for x in T if x['stu_len'] > 6.0 and x['exp_len'] < 2.5]              # expert: wait, student: go
    out['frames'] = len(T)
    out['stopped_frames'] = len(stuck)
    out['hesitate_frames(exp go, stu wait, v<0.5)'] = len(hes)
    out['rush_frames(exp wait, stu go)'] = len(rush)
    out['inbetween_frames'] = len(mid)
    out['hesitate_where'] = sorted({where(x['s']) + '/' + x['col'] for x in hes})
    out['max_abs_lat'] = max(abs(x['lat']) for x in T)
    out['lat_gt_0.6m_frames'] = sum(abs(x['lat']) > 0.6 for x in T)
    out['route_tokens_missing_frames'] = sum(not x['tok_route_ok'] for x in T)
    # pocket lane change: left route, lateral offset while in the taper/pocket
    if r.turn == 0:
        tp = [x for x in T if pocket0 <= x['s'] <= r.s_stop]
        out['pocket_max_abs_lat'] = max([abs(x['lat']) for x in tp], default=None)
    # event context
    if ev:
        t0 = ev[0]['t']; win = [x for x in T if t0 - 20 <= x['t'] <= t0]
        out['event_where'] = where(T[min(t0, len(T)) - 1]['s'])
        out['pre_event'] = [dict(t=x['t'], s=x['s'], v=x['v'], col=x['col'], stopd=x['stopd'], stu_len=x['stu_len'], exp_len=x['exp_len'],
                                 lat=x['lat'], near=x['near_car']) for x in win[::4]]
        out['pre_event_rush_frames'] = sum(x['stu_len'] > x['exp_len'] + 3 for x in win)
    # red-light details
    if m['red']:
        tr = [e_['t'] for e_ in ev if e_['type'] == 'red'][0]
        # find when own light last changed before the crossing
        tch = tr
        while tch > 0 and T[tch - 1]['col'] == T[tr - 1]['col']:
            tch -= 1
        x = T[tch]
        out['red_detail'] = dict(t_cross=tr, t_light_change=tch, light_before=T[tch - 1]['col'] if tch > 0 else None,
                                 stopd_at_change=x['stopd'], v_at_change=x['v'],
                                 needed_decel=round(x['v'] ** 2 / (2 * max(x['stopd'], 0.05)), 2),
                                 expert_would_stop=bool(x['exp_len'] < x['stu_len'] - 2),
                                 stu_len=x['stu_len'], exp_len=x['exp_len'])
        # overshoot beyond the line at its max while red
        reds = [y for y in T if y['col'] == 'R']
        out['red_detail']['max_overshoot_cm_while_red'] = round(-100 * min(y['stopd'] for y in reds), 0) if reds else None
    return out


if __name__ == '__main__':
    t0 = time.time()
    ev = json.load(open(f'data/eval_{TAG}.json', encoding='utf-8'))
    targets = [r['seed'] for r in ev['per_seed'] if (r['expert']['completed'] and not r['student']['completed']) or r['student']['red']]
    res = []; traces = {}
    for sd in targets:
        w, T = replay(sd)
        v = verdict(sd, w, T); res.append(v); traces[sd] = T
        print(sd, v['route'], v['metrics'], 'hes', v['hesitate_frames(exp go, stu wait, v<0.5)'], 'rush', v['rush_frames(exp wait, stu go)'],
              'maxlat', round(v['max_abs_lat'], 2), 'tokmiss', v['route_tokens_missing_frames'], flush=True)
    # reference: the same statistics on 15 student successes for contrast
    ok = [r['seed'] for r in ev['per_seed'] if r['student']['completed']][:15]
    ref = []
    for sd in ok:
        w, T = replay(sd); v = verdict(sd, w, T)
        ref.append({k: v[k] for k in ('seed', 'route', 'frames', 'stopped_frames', 'hesitate_frames(exp go, stu wait, v<0.5)',
                                      'rush_frames(exp wait, stu go)', 'inbetween_frames', 'max_abs_lat', 'route_tokens_missing_frames')})
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ckpt=CKPT, eval_file=f'data/eval_{TAG}.json', targets=targets,
                   failures=res, reference_successes=ref, seconds=round(time.time() - t0, 1)),
              open(f'analysis/rca_{TAG}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump(traces, open(f'analysis/traces_{TAG}.json', 'w', encoding='utf-8'), separators=(',', ':'))
    print('done', round(time.time() - t0, 1), 's')
