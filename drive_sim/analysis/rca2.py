"""RCA part 2: per-seed cause classification from traces + targeted checks (analysis only).
Needs analysis/traces_r1.json from rca.py. Usage (from drive_sim/): python analysis/rca2.py"""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import sim
from model import Student, build_tokens, obs_to_batch, stop_dist, load_student, observe_for, ROUTE_MASK, LANE_PTS, to_ego, MAX_LANES

torch.set_num_threads(1)
TAG = os.environ.get('RCA_TAG', 'r1'); CKPT = os.environ.get('RCA_CKPT', 'data/student_r1.pt')
net = load_student(CKPT)
T = {int(k): v for k, v in json.load(open(f'analysis/traces_{TAG}.json')).items()}
rca = json.load(open(f'analysis/rca_{TAG}.json', encoding='utf-8'))
TURN = 'LSR'


def replay_extra(seed):
    """Collision partner + nearest dropped own-route lane chunk per frame."""
    w = sim.World(seed); r = w.route; dropped = []
    while True:
        o = observe_for(net, w); b = obs_to_batch(o, stop_dist(r.id, w.ego['s']))
        e = w.ego; lp = to_ego(LANE_PTS, e['x'], e['y'], math.cos(e['yaw']), math.sin(e['yaw']))
        dmin = lp.norm(dim=-1).min(-1).values
        near = set(dmin.topk(MAX_LANES, largest=False).indices.tolist())
        miss = [float(dmin[j]) for j in range(LANE_PTS.shape[0]) if ROUTE_MASK[r.id, j] > 0 and j not in near]
        dropped.append(min(miss) if miss else None)
        with torch.no_grad():
            toks, pad = build_tokens(b, route_feat=net.route_feat, sig_range=net.view + 20); stu = net(toks, pad)[0].numpy().astype(np.float64)
        if w.step(stu):
            break
    partner = None
    if w.ev['collision_car']:
        xy = np.array([w.ego['x'], w.ego['y']])
        q = min(w.cars, key=lambda q: np.linalg.norm(q['p'] - xy))
        rel = 'same approach' if q['r'].a == r.a else ('oncoming' if q['r'].a == (r.a + 2) % 4 else 'crossing')
        partner = dict(ap=q['r'].a, turn=TURN[q['r'].turn], s=round(q['s'], 1), v=round(q['v'], 1), relation=rel,
                       ego_light=w.route_color(r, w.lights()), partner_light=w.route_color(q['r'], w.lights()))
    dd = [d for d in dropped if d is not None]
    return partner, dict(frames=len(dropped), frames_with_dropped_route_chunk=len(dd),
                         frames_dropped_within_20m=sum(d < 20 for d in dd), min_dropped_dist=round(min(dd), 1) if dd else None)


def runs(mask):
    """lengths of consecutive True runs"""
    out, n = [], 0
    for m in mask:
        if m: n += 1
        elif n: out.append(n); n = 0
    if n: out.append(n)
    return out


def classify(f, tr, partner):
    m = f['metrics']; r = sim.ROUTES[sim.ROUTES[0].id] if False else None
    commit = next((x for x in tr if x['stopd'] < -1.0), None)    # front passes stop line + 1 m
    pre = [x for x in tr if commit and commit['t'] - 15 <= x['t'] <= commit['t']]
    rush_commit = [x for x in pre if x['exp_len'] < 3.0 and x['stu_len'] > 6.0]
    hes = [x['v'] < 0.5 and x['exp_len'] > 6.0 and x['stu_len'] < 3.0 for x in tr]
    hes_runs = runs(hes)
    info = dict(commit_t=commit['t'] if commit else None, commit_light=commit['col'] if commit else None,
                rush_at_commit_frames=len(rush_commit),
                exp_len_at_commit_window=[x['exp_len'] for x in pre[::5]], stu_len_at_commit_window=[x['stu_len'] for x in pre[::5]],
                hesitation_frames=sum(hes), longest_hesitation_s=round(max(hes_runs, default=0) / 10, 1))
    cause, evidence = [], []
    if m['collision_car']:
        if rush_commit:
            cause.append('wrong GO at stop line (entered against expert yield)')
            evidence.append(f"{len(rush_commit)} of 15 frames before crossing the line: expert-from-state plan <3 m (wait) vs student >6 m (go)")
        if partner and 'in_box' in (f.get('event_where') or '') and tr[-1]['v'] < 0.5:
            cause.append('stuck WAIT inside intersection')
            evidence.append(f"student v={tr[-1]['v']} in box, expert-from-state plan {tr[-1]['exp_len']} m vs student {tr[-1]['stu_len']} m; hit by {partner['relation']} car on its {['G','Y','R'][partner['partner_light']]}")
    if m['red']:
        rd = f['red_detail']
        win = [x for x in tr if rd['t_cross'] - 30 <= x['t'] <= rd['t_cross']]
        creep_v = max(x['v'] for x in win)
        exp_hold = all(x['exp_len'] < 1.0 for x in win if x['stopd'] > -1.0 and x['col'] == 'R')
        if rd['max_overshoot_cm_while_red'] is not None and rd['max_overshoot_cm_while_red'] < 130 and creep_v < 1.0:
            cause.append('borderline creep over stop line on red')
            evidence.append(f"stopd when light changed {rd['stopd_at_change']} m; crossed +1 m line at {creep_v:.2f} m/s max; max overshoot {rd['max_overshoot_cm_while_red']} cm (threshold 100); expert-from-state holds (plan<1 m): {exp_hold}")
        else:
            cause.append('late/weak braking for red')
            evidence.append(f"light changed at stopd {rd['stopd_at_change']} m, v {rd['v_at_change']} (needed {rd['needed_decel']} m/s2); student plan longer than expert by {np.mean([x['stu_len'] - x['exp_len'] for x in win]):.2f} m on avg in last 3 s; crossed at {creep_v:.2f} m/s")
    if m['off_route']:
        cause.append('lateral drift / off route'); evidence.append(f"max |lat| {f['max_abs_lat']:.2f} m (training kicks clipped at 0.6 m)")
    if m['timeout'] and not (m['collision_car'] or m['off_route']):
        if info['longest_hesitation_s'] >= 3.0:
            hw = [x for x in tr if x['v'] < 0.5 and x['exp_len'] > 6.0 and x['stu_len'] < 3.0]
            where = sorted({('box' if -14 < x['stopd'] < -1 else 'line' if -1 <= x['stopd'] < 3 else 'exit' if x['stopd'] <= -14 else 'queue') + '/' + x['col'] for x in hw})
            cause.append('stuck WAIT while expert would go')
            evidence.append(f"{sum(hes)} frames (longest {info['longest_hesitation_s']} s) student stopped with plan<3 m while expert-from-state plan >6 m; at {where}; peds near in {sum(x['n_ped_near'] > 0 for x in hw)} of them")
        else:
            cause.append('slow (no long hesitation)')
    return cause, evidence, info


def coverage():
    d = np.load('data/train.npz'); N = len(d['wps'])
    rng = np.random.default_rng(0); idx = rng.choice(N, 60000, replace=False)
    ego, route, wps, lights = d['ego'][idx], d['route'][idx], d['wps'][idx], d['lights'][idx]
    # project onto own route: s and lateral
    s_arr = np.zeros(len(idx)); lat = np.zeros(len(idx))
    for rid in range(12):
        j = np.where(route == rid)[0]; r = sim.ROUTES[rid]
        for k in range(0, len(j), 4000):
            jj = j[k:k + 4000]; xy = ego[jj, :2]
            i = np.argmin(((xy[:, None, :] - r.pts[None]) ** 2).sum(-1), axis=1)
            h = r.head[i]; dx = xy[:, 0] - r.pts[i, 0]; dy = xy[:, 1] - r.pts[i, 1]
            s_arr[jj] = i * sim.RES; lat[jj] = -np.sin(h) * dx + np.cos(h) * dy
    stopd = np.array([sim.ROUTES[r_].s_stop for r_ in route]) - (s_arr + sim.CAR_L / 2)
    sbox1 = np.array([sim.ROUTES[r_].s_box1 for r_ in route])
    own = np.where(route % 3 == 0, lights[np.arange(len(idx)), route // 3, 1], lights[np.arange(len(idx)), route // 3, 0])
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(idx), 1, 2)), wps], 1), axis=1), axis=-1).sum(-1)
    v = ego[:, 3]
    def stat(mask, name):
        n = int(mask.sum())
        return dict(situation=name, samples_in_60k=n, share_pct=round(100 * n / len(idx), 2),
                    label_wait_pct=round(100 * float((plen[mask] < 3).mean()), 1) if n else None,
                    label_go_pct=round(100 * float((plen[mask] > 6).mean()), 1) if n else None)
    return dict(
        sample=len(idx), total=int(N),
        lateral_abs_pct=dict(p50=round(float(np.percentile(abs(lat), 50)), 3), p95=round(float(np.percentile(abs(lat), 95)), 3),
                             p99=round(float(np.percentile(abs(lat), 99)), 3), max=round(float(abs(lat).max()), 2)),
        situations=[
            stat((v < 0.5) & (stopd < -1) & (s_arr < sbox1), 'stopped inside intersection box'),
            stat((route % 3 == 0) & (own == 0) & (stopd > -1) & (stopd < 3) & (v < 1.0), 'left turn waiting at line on green (permissive gap)'),
            stat((own == 2) & (stopd > -1.0) & (stopd < 0.5) & (v < 1.0), 'red, front within -1..+0.5 m of line (creep zone)'),
            stat((own == 2) & (stopd > -1.0) & (stopd < 0.0), 'red, already past the line by 0-1 m'),
            stat((v < 0.5) & (stopd < -14), 'stopped on exit leg'),
        ])


if __name__ == '__main__':
    t0 = time.time()
    rows = []
    for f in rca['failures']:
        sd = f['seed']; tr = T[sd]
        partner, tok = replay_extra(sd)
        cause, ev, info = classify(f, tr, partner)
        rows.append(dict(seed=sd, route=f['route'], metrics=f['metrics'], event_where=f.get('event_where'), collision_partner=partner,
                         causes=cause, evidence=ev, decision_info=info, max_abs_lat=f['max_abs_lat'], pocket_max_abs_lat=f.get('pocket_max_abs_lat'),
                         token_check=tok))
        print(sd, f['route'], cause, flush=True)
    # mode averaging check over all traced frames: is the student plan 'in between' when the expert is clearly wait or go?
    allf = [x for tr in T.values() for x in tr]
    clear = [x for x in allf if x['exp_len'] < 2 or x['exp_len'] > 10]
    inbetween = [x for x in clear if 3 < x['stu_len'] < 8]
    wrong_mode = [x for x in clear if (x['exp_len'] < 2 and x['stu_len'] > 8) or (x['exp_len'] > 10 and x['stu_len'] < 3)]
    mode = dict(frames_with_clear_expert_decision=len(clear), student_inbetween_3_8m=len(inbetween),
                student_opposite_mode=len(wrong_mode),
                note='in-between = averaging signature; opposite mode = confident wrong decision')
    cov = coverage()
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(ckpt=CKPT, traces=f'analysis/traces_{TAG}.json', train='data/train.npz'),
               per_seed=rows, mode_check=mode, coverage=cov, seconds=round(time.time() - t0, 1))
    json.dump(out, open(f'analysis/rca2_{TAG}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(mode)); print(json.dumps(cov, indent=1)); print('done', out['seconds'])
