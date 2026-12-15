"""cyc8 diagnosis of the turn-around failure (training-range clo maps, seeds 70,000,000.. = never used for data or eval).
python diag/d1_turn.py find   N      -> diag/turn_seeds.json  (expert rollouts, keep seeds where the expert turns around)
python diag/d1_turn.py tf     NAME=CKPT,...   -> diag/tf_<NAME>.json   teacher-forced per-step comparison along the expert run
python diag/d1_turn.py cl     NAME=CKPT,...   -> diag/cl_<NAME>.json   closed-loop classification
Run from drive_sim_x8/."""
import sys, os, json, math, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.getcwd())
import sim, scen

SEED0 = 70_000_000
PH = ['approach', 'stop_wait', 'reverse', 'cusp', 'fwd_arc', 'exit_join', 'post_turn']


def ctrl(w, wps):
    e = w.ego; sc = e.get('steer_cmd', 0.0)
    out = w.control(wps); e['steer_cmd'] = sc
    return out


def plen(wps):
    return float(np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], wps]), axis=0), axis=1).sum())


def phase(w, wps_exp, turned):
    e = w.ego
    if w.mode == 'drive':
        if w.turn_pending:
            return 'approach' if abs(e['v']) >= 0.3 else 'stop_wait'
        return 'post_turn' if turned else None
    xm = w._xm
    if xm is None:
        return 'stop_wait'
    pts, dirn = xm['segs'][xm['i']]
    last = xm['i'] >= len(xm['segs']) - 1
    rem = (len(pts) - 1 - xm['k']) * 0.1
    if plen(wps_exp) < 0.3 or (rem < 0.6 and abs(e['v']) < 0.15 and not last):
        return 'cusp'
    if last:
        return 'exit_join'
    return 'reverse' if dirn < 0 else 'fwd_arc'


_nets = {}


def nets(spec):
    import torch
    from model import load_student
    torch.set_num_threads(1)
    if not _nets:
        for it in spec.split(','):
            n, p = it.split('=')
            _nets[n] = load_student(p)
    return _nets


def find_job(seed):
    sim.DEADZONE = 0.5
    mp = scen.build_clo(seed, held=False)
    if mp.params['variant'] != 'far':
        return dict(seed=seed, turn=False, skip=True)
    w = scen.SWorld(mp, seed)
    while not w.step(scen.expert_plan_s(w)):
        pass
    import scen_eval
    m = w.metrics()
    return dict(seed=seed, turn=w.rerouted == 'turn', out=scen_eval.outcome(m), steps=m['steps'], params=mp.params,
                nseg=len(w._xm['segs']) if w._xm else 0)


def tf_job(args):
    """Expert drives; every step each student plans from the same state (shadow)."""
    seed, spec = args
    import student_s
    sim.DEADZONE = 0.5
    N = nets(spec)
    mp = scen.build_clo(seed, held=False); w = scen.SWorld(mp, seed)
    rows = []; turned = False
    while True:
        we = scen.expert_plan_s(w)
        ph = phase(w, we, turned)
        if ph is not None:
            se, ae, de = ctrl(w, we)
            r = dict(ph=ph, v=round(w.ego['v'], 3), pe=round(plen(we), 3), de=de, se=round(se, 4), ae=round(ae, 3))
            nv = scen.man_nav(w)
            r['nav_nz'] = bool(np.abs(nv).sum() > 0); r['gear'] = int(nv[0] - nv[1])
            for n, net in N.items():
                ws = student_s.plan_s(net, w)
                ss, as_, ds = ctrl(w, ws)
                r[n] = [round(float(np.linalg.norm(ws - we, axis=1).mean()), 3), round(ss, 4), round(as_, 3), ds, round(plen(ws), 3)]
            rows.append(r)
        mode0 = w.mode
        done = w.step(we)
        if mode0 == 'man' and w.mode == 'drive':
            turned = True
        if done:
            break
    return dict(seed=seed, rows=rows, out_expert=w.metrics()['completed'])


def cl_job(args):
    seed, spec, name = args
    import student_s, scen_eval
    sim.DEADZONE = 0.5
    net = nets(spec)[name]
    mp = scen.build_clo(seed, held=False); w = scen.SWorld(mp, seed)
    t_man = t_done = None; rev_cmd = 0; rev_act = 0; man_steps = 0; nav_zero = 0; seg_max = 0; dir_sw = 0; last_sign = 0
    xy_hist = []; first_rev_cmd = None; pend_t = None; min_v_pend = 99.0
    while True:
        ws = student_s.plan_s(net, w)
        st, ac, dn = ctrl(w, ws)
        if w.turn_pending and w.mode == 'drive':
            pend_t = w.step_i if pend_t is None else pend_t; min_v_pend = min(min_v_pend, abs(w.ego['v']))
        if w.mode == 'man':
            man_steps += 1
            if getattr(net, 'nav', False) and np.abs(scen.man_nav(w)).sum() == 0:
                nav_zero += 1
            if dn < 0:
                rev_cmd += 1; first_rev_cmd = w.step_i if first_rev_cmd is None else first_rev_cmd
            if w._xm:
                seg_max = max(seg_max, w._xm['i'])
        mode0 = w.mode
        done = w.step(ws)
        v = w.ego['v']
        if mode0 == 'man' or w.mode == 'man':
            sg = 1 if v > 0.05 else (-1 if v < -0.05 else 0)
            if sg and last_sign and sg != last_sign:
                dir_sw += 1
            if sg:
                last_sign = sg
            if v < -0.05:
                rev_act += 1
        if w.mode == 'man' and t_man is None:
            t_man = w.step_i
        if mode0 == 'man' and w.mode == 'drive':
            t_done = w.step_i
        xy_hist.append((w.ego['x'], w.ego['y']))
        if done:
            break
    m = w.metrics(); out = scen_eval.outcome(m)
    ev = [x for x in w.events if x['type'] != 'note']
    moved10 = float(np.linalg.norm(np.array(xy_hist[-1]) - np.array(xy_hist[max(0, len(xy_hist) - 100)])))
    if w.rerouted != 'turn':
        cls = 'not_turn_case'
    elif out == 'ok':
        cls = 'ok'
    elif t_man is None:
        cls = 'never_enters_man(' + out + ('' if min_v_pend < 0.3 else ',never_stopped') + ')'
    elif t_done is not None:
        cls = 'fails_after_turn(' + out + ')'
    elif m['reverse_m'] < 0.3:
        cls = 'never_reverses(' + ('collide' if out in ('fault', 'unavoid') else 'stuck' if moved10 < 0.5 else out) + ')'
    elif out in ('fault', 'unavoid'):
        cls = 'reverses_then_collides'
    elif out == 'off':
        cls = 'reverses_then_diverges(off)'
    else:
        cls = 'reverses_then_' + ('stuck' if moved10 < 0.5 else 'timeout')
    return dict(seed=seed, cls=cls, out=out, t_pend=pend_t, t_man=t_man, t_done=t_done, reverse_m=round(m['reverse_m'], 2), rev_cmd=rev_cmd,
                rev_act=rev_act, man_steps=man_steps, nav_zero=nav_zero, seg_max=seg_max, dir_sw=dir_sw, moved_last10s=round(moved10, 2),
                events=ev[-2:], steps=m['steps'], min_v_pend=round(min_v_pend, 3))


if __name__ == '__main__':
    mode = sys.argv[1]; P = int(os.environ.get('PROCS', 14)); t0 = time.time()
    os.makedirs('diag', exist_ok=True)
    if mode == 'find':
        n = int(sys.argv[2])
        with Pool(P) as p:
            res = p.map(find_job, range(SEED0, SEED0 + n), chunksize=1)
        tr = [r for r in res if r.get('turn')]
        json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seed0=SEED0, n_scanned=n, n_far=sum(not r.get('skip') for r in res),
                       turn=tr, others=[r for r in res if not r.get('skip') and not r.get('turn')]), open('diag/turn_seeds.json', 'w'), indent=1, default=str)
        print('turn seeds', len(tr), 'expert ok', sum(r['out'] == 'ok' for r in tr), f'{time.time() - t0:.0f}s')
    else:
        spec = sys.argv[2]; names = [x.split('=')[0] for x in spec.split(',')]
        seeds = [r['seed'] for r in json.load(open('diag/turn_seeds.json'))['turn']][:int(os.environ.get('NSEED', 100))]
        if mode == 'tf':
            with Pool(P) as p:
                res = p.map(tf_job, [(s, spec) for s in seeds], chunksize=1)
            json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), spec=spec, seeds=seeds, res=res), open(f'diag/tf_{"_".join(names)}.json', 'w'))
        else:
            for n in names:
                with Pool(P) as p:
                    res = p.map(cl_job, [(s, spec, n) for s in seeds], chunksize=1)
                json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), spec=spec, name=n, seeds=seeds, res=res), open(f'diag/cl_{n}.json', 'w'), default=str)
                import collections
                print(n, dict(collections.Counter(r['cls'] for r in res)), flush=True)
        print('done', f'{time.time() - t0:.0f}s')
