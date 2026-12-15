"""d1 regression diagnosis (coordinator request 2026-12-14). Run from drive_sim_d1 with e1 flags in env.
  python diag/d1_regress.py parity   -> diag/parity.json   (a) train-vs-eval ext features / slot order / DWorld==SWorld
  python diag/d1_regress.py val      -> diag/val.json      (b) per-bucket val ADE, d1 BASE vs r2 on the same d1 val samples
  python diag/d1_regress.py replay   -> diag/replay.json   (c) rot failures: timeout vs fault, where/why stuck
  python diag/d1_regress.py zero     -> diag/zero.json     (d) BASE with ext inputs zeroed at eval (rot_h+rot_t, uns_t of EVAL-R2)
EVAL-R2 seeds only (never FINAL-LOCK)."""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np

P = int(os.environ.get('DIAG_PROCS', '4'))


def parity():
    import torch, scen, sim, d1world, student_s
    from d1world import DWorld, car_ids, ext_feats
    from model import load_student
    net = load_student('data/d1_base_s10.pt'); sim.DEADZONE = 0.5
    rep = dict(n_states=0, slot_pos_err_max=0.0, tok_ext_diff_max=0.0, dworld_ego_diff_max=0.0, dworld_ext_diff_max=0.0, ext_stats={})
    for fam in ('rot', 'uns'):
        st = dict(n_cars=0, blink=[0, 0, 0], arrived=0, age_sum=0.0, ego_arrived=0, n=0)
        for k in range(12):
            seed = 6_900_000_000 + 1000 * k + (0 if fam == 'rot' else 500)
            mp = scen.BUILDERS[fam](seed, held=bool(k % 2)); w1 = scen.SWorld(mp, seed)
            mp2 = scen.BUILDERS[fam](seed, held=bool(k % 2)); w2 = DWorld(mp2, seed, dart=0.0, pmix=None, dis=None, jitter=None)
            for t in range(500):
                wps = scen.expert_plan_s(w1); wps2 = scen.expert_plan_s(w2)
                if t % 5 == 0:
                    ids = car_ids(w1); ce, ee = ext_feats(w1, ids); s = scen.sample_s(w1)
                    pos = {c['id']: np.array(c['p'][:2]) for c in w1.perc_cars}
                    for j in range(len(ids)):
                        if ids[j] >= 0:
                            assert s['car_m'][j] > 0.5
                            rep['slot_pos_err_max'] = max(rep['slot_pos_err_max'], float(np.abs(pos[int(ids[j])] - s['cars'][j][:2]).max()))
                        else:
                            assert s['car_m'][j] < 0.5
                    toks, pad = student_s.tokens_world(net, w1)
                    K = int((s['car_m'] > 0.5).sum())
                    rep['tok_ext_diff_max'] = max(rep['tok_ext_diff_max'], float(np.abs(toks['car'][0, :K, -5:].numpy() - ce[:K]).max()) if K else 0.0,
                                                  float(np.abs(toks['ego'][0, 0, -2:].numpy() - ee).max()))
                    ids2 = car_ids(w2); ce2, ee2 = ext_feats(w2, ids2)
                    rep['dworld_ego_diff_max'] = max(rep['dworld_ego_diff_max'], abs(w1.ego['x'] - w2.ego['x']) + abs(w1.ego['y'] - w2.ego['y']))
                    if (ids == ids2).all():
                        rep['dworld_ext_diff_max'] = max(rep['dworld_ext_diff_max'], float(np.abs(ce - ce2).max()), float(np.abs(ee - ee2).max()))
                    else:
                        rep['dworld_ext_diff_max'] = max(rep['dworld_ext_diff_max'], 99.0)
                    m = ids >= 0; st['n_cars'] += int(m.sum()); st['n'] += 1
                    for b in range(3): st['blink'][b] += int(ce[m, b].sum())
                    st['arrived'] += int(ce[m, 3].sum()); st['age_sum'] += float(ce[m, 4].sum()); st['ego_arrived'] += int(ee[0])
                    rep['n_states'] += 1
                d1 = w1.step(wps); d2 = w2.step(wps2)
                if d1 or d2:
                    break
        rep['ext_stats'][fam + '_eval_rollouts'] = dict(n_states=st['n'], cars=st['n_cars'], blink_frac=[round(x / max(1, st['n_cars']), 3) for x in st['blink']],
                                                       arrived_frac=round(st['arrived'] / max(1, st['n_cars']), 4), ego_arrived_frac=round(st['ego_arrived'] / max(1, st['n']), 4))
    # training data distribution of the same features (d1_scen_e, by family)
    z = np.load('data/d1_scen_e.npz', allow_pickle=True)
    src = z['src']; cm = z['car_m'] > 0.5; ce = z['cext'].astype(np.float32); ee = z['eext'].astype(np.float32)
    for fam in ('rot', 'uns'):
        fi = scen.FAMILIES.index(fam); sel = np.where(src == fi)[0][::7]
        m = cm[sel]; c = ce[sel][m]
        rep['ext_stats'][fam + '_train_scen_e'] = dict(n_states=int(len(sel)), cars=int(m.sum()), blink_frac=[round(float(c[:, b].mean()), 3) for b in range(3)],
                                                      arrived_frac=round(float(c[:, 3].mean()), 4), ego_arrived_frac=round(float(ee[sel, 0].mean()), 4))
    return rep


def val():
    os.environ['D1_DEV'] = 'cpu'
    import torch, d1data, train_d1_gpu as T
    from model import load_student
    torch.set_num_threads(P)
    man = [dict(file='drive_sim_d1/data/d1_scen_e.npz', tag=''), dict(file='drive_sim_d1/data/d1_scen_d.npz', tag='dag'), dict(file='drive_sim_d1/data/d1_map_e.npz', tag='')]
    d, _ = d1data.load_all(man, log=lambda m: print(m, flush=True))
    vmask = (d['episode'] % 20) == 0; B_ = d1data.BUCKETS; g = np.random.default_rng(0); sel = []
    for i, b in enumerate(B_):
        ii = np.where(vmask & (d['bucket'] == i))[0]
        if len(ii):
            sel.append(g.choice(ii, min(3000, len(ii)), replace=False))
    sel = np.sort(np.concatenate(sel)); G = T.build_store(d, sel); T.EXT = True
    nets = {n: load_student(f) for n, f in [('d1_base_s10', 'data/d1_base_s10.pt'), ('d1_base_s11', 'data/d1_base_s11.pt'), ('d1_base_s12', 'data/d1_base_s12.pt'),
                                             ('r2_s3', '../drive_sim_r2/data/r2_s3.pt'), ('r2_s4', '../drive_sim_r2/data/r2_s4.pt'), ('r2_s5', '../drive_sim_r2/data/r2_s5.pt')]}
    errs = {n: [] for n in nets}; zerr = []
    with torch.no_grad():
        for k in range(0, len(sel), 1024):
            ii = torch.arange(k, min(len(sel), k + 1024)); tk, pd = T.gtokens(G, ii); y = G['wps'][ii]
            for n, m in nets.items():
                t2 = dict(tk)
                if not getattr(m, 'ext', False):
                    t2['car'] = tk['car'][..., :-5]; t2['ego'] = tk['ego'][..., :-2]
                errs[n].append((m(t2, pd, with_aux=True)[0] - y).norm(dim=-1).mean(-1))
            t0 = dict(tk); t0['car'] = torch.cat([tk['car'][..., :-5], torch.zeros_like(tk['car'][..., -5:])], -1); t0['ego'] = torch.cat([tk['ego'][..., :-2], torch.zeros_like(tk['ego'][..., -2:])], -1)
            zerr.append((nets['d1_base_s10'](t0, pd, with_aux=True)[0] - y).norm(dim=-1).mean(-1))
    vb = G['bucket'].long().numpy(); out = {}
    for n in list(nets) + ['d1_base_s10_extzero']:
        e = torch.cat(errs[n] if n in errs else zerr).numpy()
        out[n] = dict(all=round(float(e.mean()), 4), **{b: round(float(e[vb == i].mean()), 4) for i, b in enumerate(B_) if (vb == i).any()})
    return dict(n=int(len(sel)), labels='d1 (e1-fixed expert) val samples, episode%20==0, <=3000 per bucket; ADE (m), mean over waypoints', ade=out)


def _rot_case(a):
    import scen, sim
    from scen_eval import run
    seed, held, ck = a
    r = run(('rot', seed, held, True, ck))
    fr = r['ep']['drivers']['expert']['frames']; v = np.array([f['e'][3] for f in fr]); xy = np.array([f['e'][:2] for f in fr])
    stopped = int((np.abs(v) < 0.2).sum()); last_move = int(np.where(np.abs(v) > 0.5)[0].max()) if (np.abs(v) > 0.5).any() else 0
    fin = fr[-1]; ex, ey = fin['e'][0], fin['e'][1]; yaw = fin['e'][2]
    near = []
    for c in fin['c']:
        dx, dy = c[1] - ex, c[2] - ey; lx = np.cos(yaw) * dx + np.sin(yaw) * dy; ly = -np.sin(yaw) * dx + np.cos(yaw) * dy
        if np.hypot(dx, dy) < 25: near.append([round(float(lx), 1), round(float(ly), 1)])
    return dict(seed=seed, out=r['out'], steps=len(fr), stopped_steps=stopped, last_move_step=last_move, dist_travelled=round(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()), 1),
                final_v=round(float(v[-1]), 2), cars_within_25m_egoframe=near[:6], tags=r['tags'], det=r.get('det'))


def replay():
    from multiprocessing import Pool
    import sets_e1
    SL = {s[0]: s for s in sets_e1.EVAL_R2}
    E = {n: json.load(open(f'data/eval_s/{n}_evalr2.json', encoding='utf-8')) for n in ('d1_base_s10', 'd1_base_s11', 'd1_base_s12', 'r2_s3', 'r2_s4', 'r2_s5', 'expert')}
    out = dict(counts={}, cases={})
    for n, e in E.items():
        c = {}
        for sl in ('rot_h', 'rot_t'):
            for r in e['sets'][sl]['per_seed']:
                c[r['out']] = c.get(r['out'], 0) + 1
        out['counts'][n] = c
    # timeouts of BASE s11 (worst) that r2_s4 solved; replay both
    R = {n: {(sl, r['seed']): r['out'] for sl in ('rot_h', 'rot_t') for r in E[n]['sets'][sl]['per_seed']} for n in E}
    cases = [k for k in R['d1_base_s11'] if R['d1_base_s11'][k] in ('timeout', 'fault') and R['r2_s4'][k] == 'ok'][:16]
    for nm, ck in (('d1_base_s11', 'data/d1_base_s11.pt'), ('r2_s4', '../drive_sim_r2/data/r2_s4.pt')):   # one Pool per ckpt (scen_eval caches _net per process)
        with Pool(P) as p:
            out['cases'][nm] = p.map(_rot_case, [(s, SL[sl][6], ck) for sl, s in cases], chunksize=1)
    out['cases_json_out'] = {f'{sl}:{s}': dict(base_s11=R['d1_base_s11'][(sl, s)], r2_s4=R['r2_s4'][(sl, s)]) for sl, s in cases}
    # same-seed overlap of failures across BASE seeds
    fails = {n: {k for k, o in R[n].items() if o != 'ok'} for n in R}
    out['overlap'] = dict(base_all3=len(fails['d1_base_s10'] & fails['d1_base_s11'] & fails['d1_base_s12']), r2_all3=len(fails['r2_s3'] & fails['r2_s4'] & fails['r2_s5']),
                          base_any=len(fails['d1_base_s10'] | fails['d1_base_s11'] | fails['d1_base_s12']), expert_fail=len(fails['expert']),
                          base_fail_where_expert_ok=len((fails['d1_base_s10'] | fails['d1_base_s11'] | fails['d1_base_s12']) - fails['expert']))
    return out


def _zinit():
    import evalr1, d1world
    evalr1._init()
    def z(w, ids):
        return np.zeros((len(ids), d1world.EXT_CAR), np.float32), np.zeros(d1world.EXT_EGO, np.float32)
    d1world.ext_feats = z


def _zjob(a):
    import evalr1
    return evalr1.job(a)


def zero():
    from multiprocessing import Pool
    import sets_e1
    SL = [s for s in sets_e1.EVAL_R2 if s[0] in ('rot_h', 'rot_t', 'uns_t')]
    out = {}
    for name in ('d1_base_s10', 'd1_base_s11'):
        ck = f'data/{name}.pt'
        jobs = [(sl, kind, what, s0 + i, held, ctrl, ck) for sl, fam, kind, what, s0, n, held, ctrl in SL for i in range(n)]
        with Pool(P, initializer=_zinit) as p:
            res = p.map(_zjob, jobs, chunksize=2)
        E = json.load(open(f'data/eval_s/{name}_evalr2.json', encoding='utf-8'))
        o = {}
        for sl in ('rot_h', 'rot_t', 'uns_t'):
            z = [r for s, r in res if s == sl]; on = E['sets'][sl]['per_seed']
            cnt = lambda rows: {k: sum(r['out'] == k for r in rows) for k in ('ok', 'fault', 'timeout', 'red', 'off', 'unavoid')}
            o[sl] = dict(ext_zero=cnt(z), ext_on=cnt(on))
        out[name] = o; print(name, json.dumps(o), flush=True)
    return out


if __name__ == '__main__':
    what = sys.argv[1]; t0 = time.time()
    r = dict(parity=parity, val=val, replay=replay, zero=zero)[what]()
    r = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), what=what, seconds=round(time.time() - t0), flags={k: v for k, v in os.environ.items() if k.startswith('EXPERT_FIX')}, result=r)
    json.dump(r, open(f'diag/{what}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(what, 'done', round(time.time() - t0), 's', flush=True)
