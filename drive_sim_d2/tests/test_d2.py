"""d2 Phase A unit tests (CPU only). python tests/test_d2.py  -> logs/tests_phaseA.json. Seeds used here: 6,100,000,000+ (d2 test range)."""
import json, math, os, sys, time, traceback, copy
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np
import torch
import sim, scen, maps, student_s
import model as mdl
import d2_labels, d2_geom, d2_model, d2_filter

TSEED = 6_100_000_000
R = {}


def test(fn):
    t0 = time.time()
    try:
        info = fn(); R[fn.__name__] = dict(ok=True, info=info, sec=round(time.time() - t0, 1))
    except Exception as e:
        R[fn.__name__] = dict(ok=False, err=repr(e)[:500], tb=traceback.format_exc()[-1500:], sec=round(time.time() - t0, 1))
    print(('PASS ' if R[fn.__name__]['ok'] else 'FAIL ') + fn.__name__, json.dumps(R[fn.__name__].get('info', R[fn.__name__].get('err')), default=str)[:400], flush=True)
    return fn


@test
def labels_synthetic():
    T, dt = 60, 0.2; t = np.arange(T) * dt
    ego = np.stack([5 * t, np.zeros(T), np.zeros(T), np.full(T, 5.0)], 1).astype(np.float32)
    cars = np.zeros((T, 24, 4), np.float32); cm = np.zeros((T, 24), np.float32)
    # car A: crossing (heading +y) at x=30, 6 m/s; car B: oncoming at y=3.5, 8 m/s, disappears at sample 30
    for i in range(T):
        A = [30.0, -20 + 6 * t[i], math.pi / 2, 6.0]; B = [60 - 8 * t[i], 3.5, math.pi, 8.0]
        rows = [A] + ([B] if i < 30 else [])
        order = np.argsort([math.hypot(r[0] - ego[i, 0], r[1] - ego[i, 1]) for r in rows])   # observation order = by distance
        for k, j in enumerate(order):
            cars[i, k] = rows[j]; cm[i, k] = 1
    peds = np.zeros((T, 8, 4), np.float32); pm = np.zeros((T, 8), np.float32)
    for i in range(T):
        peds[i, 0] = [20, 5 - 1.2 * t[i], 0, -1.2]; pm[i, 0] = 1
    fut, fm, kind, st = d2_labels.episode_futures(ego, cars, cm, peds, pm, dt)
    errs = []; nval = 0; inval_ok = True
    for i in range(T):
        ex = ego[i, 0]
        for s in range(d2_labels.KF):
            if kind[i, s] == 0:
                continue
            for h in range(8):
                th = t[i] + 0.5 * (h + 1)
                valid = (fm[i, s] >> h) & 1
                x0 = fut[i, s, h, 0] + ex; y0 = fut[i, s, h, 1]
                cands = [(30.0, -20 + 6 * th), (60 - 8 * th, 3.5), (20.0, 5 - 1.2 * th)]
                if valid:
                    nval += 1; errs.append(min(math.hypot(x0 - a, y0 - b) for a, b in cands))
                    if th >= T * dt - 1e-6 or (abs(y0 - 3.5) < 0.01 and th > 29 * dt + 1e-6):
                        inval_ok = False
    assert nval > 300 and max(errs) < 1e-3, (nval, max(errs))
    assert inval_ok, 'future beyond track end marked valid'
    return dict(valid_entries=nval, max_err=float(max(errs)), **st)


@test
def labels_vs_sim_truth():
    """real scenario episodes (expert drives): perceived-object futures from d2_labels vs the true future of the same NPC id."""
    errs, n_ep = [], 0
    for fam, seed in (('uns', TSEED + 1), ('rot', TSEED + 2), ('obs', TSEED + 3)):
        mp = scen.BUILDERS[fam](seed, held=False); w = scen.SWorld(mp, seed)
        E, C, CM, P, PM, GT = [], [], [], [], [], []
        while True:
            if w.step_i % 2 == 0:
                s = scen.sample_s(w); E.append(s['ego']); C.append(s['cars']); CM.append(s['car_m']); P.append(s['peds']); PM.append(s['ped_m'])
                GT.append({c['id']: (float(c['p'][0]), float(c['p'][1])) for c in w.cars})
            if w.step(scen.expert_plan_s(w)) or w.step_i > 400:
                break
        n_ep += 1
        ego = np.array(E); fut, fm, kind, _ = d2_labels.episode_futures(ego, np.array(C), np.array(CM), np.array(P), np.array(PM), 0.2)
        for i in range(len(E)):
            ex, ey, yaw = ego[i, :3]; c, s_ = math.cos(yaw), math.sin(yaw)
            for k in range(d2_labels.KF):
                if kind[i, k] != 1:
                    continue
                # identify the NPC id at time i: nearest true car to the slot's t=0 position (first future step minus motion is unknown ->
                # use the perceived car list: nearest perceived car to the 0.5 s future, then nearest true id)
                for h in (1, 3, 7):   # 1.0 s, 2.0 s, 4.0 s
                    if not (fm[i, k] >> h) & 1:
                        continue
                    j = i + int(round((h + 1) * 0.5 / 0.2))
                    if j >= len(GT) or (h + 1) * 0.5 / 0.2 != int((h + 1) * 0.5 / 0.2):
                        continue
                    fx, fy = fut[i, k, h, 0], fut[i, k, h, 1]
                    wx, wy = ex + c * fx - s_ * fy, ey + s_ * fx + c * fy
                    # true position at j of the id that was nearest to this slot's agent at time i
                    xi = C[i][CM[i] > 0.5]; d0 = np.hypot(xi[:, 0] - ex, xi[:, 1] - ey); o = np.argsort(d0)
                    if k >= len(o):
                        continue
                    ax, ay = xi[o[k], 0], xi[o[k], 1]
                    gid = min(GT[i], key=lambda q: math.hypot(GT[i][q][0] - ax, GT[i][q][1] - ay))
                    if gid in GT[j]:
                        errs.append((h, math.hypot(GT[j][gid][0] - wx, GT[j][gid][1] - wy)))
    e = np.array([x[1] for x in errs])
    assert len(e) > 50, len(e)
    q90 = float(np.quantile(e, 0.9))
    assert q90 < 0.5, q90
    return dict(n=len(e), median=float(np.median(e)), q90=q90, max=float(e.max()), by_h={str(h): round(float(np.median([x[1] for x in errs if x[0] == h])), 4) for h in (1, 3, 7)})


@test
def geom_penalties():
    B = 4; exp = torch.zeros(B, 8, 2); exp[:, :, 0] = torch.linspace(1, 8, 8)          # expert: slow straight, ends at x=8
    pred = exp.clone(); pred[1, :, 0] = torch.linspace(3, 24, 8)                          # sample 1 drives fast (x to 24)
    pred[2, :, 1] = 4.0                                                                    # sample 2 shifted 4 m left
    fut = torch.zeros(B, 6, 8, 3); kind = torch.zeros(B, 6, dtype=torch.long); val = torch.zeros(B, 6, 8, dtype=torch.bool)
    fut[:, 0, :, 0] = 15.0; kind[:, 0] = 1; val[:, 0] = True                              # stopped car at x=15 ahead
    fut[:, 1, :, 0] = -6.0; fut[:, 1, :, 0] += torch.linspace(1.5, 12, 8); kind[:, 1] = 1; val[:, 1] = True   # rear car catching up
    pred.requires_grad_(True)
    pc = d2_geom.collision_pen(pred, exp, fut, val, kind)
    lane = torch.zeros(B, 2, 10, 2); lane[:, 0, :, 0] = torch.linspace(-5, 40, 10); lane[:, 1, :, 0] = torch.linspace(-5, 40, 10); lane[:, 1, :, 1] = 3.5
    ok = torch.tensor([[True, False]] * B)
    po = d2_geom.offroad_pen(pred, exp, lane, ok)
    (pc.sum() + po.sum()).backward()
    assert float(pc[0]) == 0 and float(pc[3]) == 0, pc
    assert float(pc[1]) > 0.1, pc
    assert float(pc[2]) == 0, pc            # lateral shift avoids the car (and the rear-car overlap is ignored)
    assert float(po[0]) == 0 and float(po[1]) == 0 and float(po[2]) > 1.0, po
    assert pred.grad[1].abs().sum() > 0 and pred.grad[2].abs().sum() > 0
    # rear car: expert slow, pred stays still -> rear car overlaps pred more than expert, but ignored
    pred2 = torch.zeros(1, 8, 2); pc2 = d2_geom.collision_pen(pred2, exp[:1], fut[:1, 1:2], val[:1, 1:2], kind[:1, 1:2])
    return dict(col=pc.detach().tolist(), off=po.detach().tolist(), rear=float(pc2))


@test
def model_mm_roundtrip():
    cfg = dict(student_s.CFG); net = d2_model.StudentMM(mm=16, **cfg); net.eval()
    A = torch.randn(16, 8, 2); A[0] = 0; net.anchors.copy_(A)
    mp = scen.BUILDERS['uns'](TSEED + 5, held=False); w = scen.SWorld(mp, TSEED + 5)
    toks, pad = student_s.tokens_world(net, w)
    with torch.no_grad():
        traj, logit = net.modes(toks, pad); plan = net(toks, pad)
    assert traj.shape == (1, 16, 8, 2) and logit.shape == (1, 16)
    assert torch.allclose(plan[0], traj[0, logit[0].argmax()])
    p = 'data/_test_mm.pt'; cfg2 = dict(cfg, mm=16)
    torch.save(dict(state=net.state_dict(), cfg=cfg2, max_obj=scen.MAX_OBJ), p)
    n2 = mdl.load_student(p)
    with torch.no_grad():
        plan2 = n2(*student_s.tokens_world(n2, w))
    os.remove(p)
    assert isinstance(n2, d2_model.StudentMM) and torch.allclose(plan, plan2)
    y = A[[3, 0, 7]] + 0.01; assert d2_model.assign(y, A).tolist() == [3, 0, 7]
    # single-head checkpoint still loads as model.Student
    n3 = mdl.load_student('../drive_sim_r2/data/student_r2.pt'); assert type(n3) is mdl.Student
    return dict(plan=plan[0, -1].tolist())


@test
def toy_bimodal_creep():
    """mechanism check: same input, label 'wait' (zeros) or 'go' (10 m) 50/50 (+ small noise). Single L1 head vs 2-anchor WTA+CE."""
    torch.manual_seed(0); go = torch.zeros(8, 2); go[:, 0] = torch.linspace(1.25, 10, 8)
    res = {}
    for frac in (0.5, 0.6):
        single = torch.zeros(8, 2, requires_grad=True); off = torch.zeros(2, 8, 2, requires_grad=True); lg = torch.zeros(2, requires_grad=True)
        anc = torch.stack([torch.zeros(8, 2), go * 0.9])
        opt = torch.optim.Adam([single, off, lg], lr=0.05)
        for it in range(600):
            lab = (torch.rand(256) < frac).float()[:, None, None]
            y = lab * go + 0.05 * torch.randn(256, 8, 2)
            l1 = (single[None] - y).abs().mean()
            traj = (anc + off)[None].expand(256, -1, -1, -1); L, win, _ = d2_model.mm_loss(traj, lg[None].expand(256, -1), y, torch.ones(256), 1.0, anc)
            opt.zero_grad(); (l1 + L).backward(); opt.step()
        mm_plan = (anc + off)[lg.argmax()].detach()
        res[str(frac)] = dict(single_len=round(float(d2_model.mdl.torch.tensor(0) + single.detach()[:, 0].abs().max()), 2) if False else round(float(np.linalg.norm(np.diff(np.vstack([[0, 0], single.detach().numpy()]), axis=0), axis=1).sum()), 2),
                              mm_top_len=round(float(np.linalg.norm(np.diff(np.vstack([[0, 0], mm_plan.numpy()]), axis=0), axis=1).sum()), 2),
                              mm_p_go=round(float(torch.softmax(lg, 0)[1]), 3))
    assert res['0.6']['mm_top_len'] > 9 and abs(res['0.6']['mm_p_go'] - 0.6) < 0.08
    return res


def _world_with_car_ahead(dist, fam='uns', seed=TSEED + 7):
    mp = scen.BUILDERS[fam](seed, held=False); w = scen.SWorld(mp, seed)
    for _ in range(5):
        w.step(scen.expert_plan_s(w))
    e = w.ego; c, s = math.cos(e['yaw']), math.sin(e['yaw'])
    w.cars = [dict(id=999, p=np.array([e['x'] + c * dist, e['y'] + s * dist]), yaw=e['yaw'], v=0.0, L=sim.CAR_L, W=sim.CAR_W)]
    w.peds = []
    return w


@test
def filter_checks():
    w = _world_with_car_ahead(12.0)
    v = 6.0; w.ego['v'] = v
    go = np.stack([v * 0.5 * np.arange(1, 9), np.zeros(8)], 1)
    stop = d2_filter.stop_traj(go, v)
    left = go.copy(); left[:, 1] = np.linspace(1.0, 8.0, 8)
    tf, kinds = d2_filter.check(w, np.stack([go, stop, left]))
    assert kinds[0] == 'col' and np.isfinite(tf[0]), (tf, kinds)
    assert not np.isfinite(tf[1]), (tf, kinds)
    assert kinds[2] in ('off', 'col'), (tf, kinds)
    i, info = d2_filter.select(w, np.stack([go, left, stop]), None)
    assert i == 2
    # rear car (behind, same heading, fast) must NOT veto a stop
    w2 = _world_with_car_ahead(-8.0); w2.cars[0]['v'] = 8.0; w2.ego['v'] = 3.0
    tf2, k2 = d2_filter.check(w2, d2_filter.stop_traj(go, 3.0)[None])
    assert not np.isfinite(tf2[0]), (tf2, k2)
    # red light on the original signalised map
    out = {}
    for seed in range(TSEED + 20, TSEED + 60):
        ww = sim.World(seed)
        for _ in range(400):
            r = ww.route; col = ww.route_color(r, ww.lights()); front = ww.ego['s'] + sim.CAR_L / 2
            if col == sim.RED and 3.0 < r.s_stop - front < 10.0:
                vv = max(ww.ego["v"], 8.0); g = np.stack([vv * 0.5 * np.arange(1, 9), np.zeros(8)], 1)
                ww.cars = []; ww.peds = []
                tf3, k3 = d2_filter.check(ww, np.stack([g, d2_filter.stop_traj(g, 0.0)]))
                out = dict(seed=seed, kinds=k3, tf=tf3.tolist()); break
            if ww.step(sim.expert_plan(ww)):
                break
        if out:
            break
    assert out and out['kinds'][0] == 'stop' and out['kinds'][1] == '', out
    return dict(tf=tf.tolist(), kinds=kinds, red=out)


@test
def filter_stop_sign():
    """all-way stop: a 'go' candidate crossing the line before stopping -> 'stop' violation."""
    old = scen.UNS_CTRL13; scen.UNS_CTRL13 = 'allstop'
    try:
        found = None
        for seed in range(TSEED + 100, TSEED + 130):
            mp = scen.BUILDERS['uns'](seed, held=False); w = scen.SWorld(mp, seed)
            for _ in range(500):
                zs = [z for z in w.route.zones if z.get('stop') and (0, z['key']) not in w.stopped_ok]
                front = w.ego['s'] + scen.HL
                if zs and 2.0 < zs[0]['line'] - front < 10.0:
                    w.cars = []; w.peds = []
                    vv = max(w.ego["v"], 8.0); g = np.stack([vv * 0.5 * np.arange(1, 9), np.zeros(8)], 1)
                    tf, k = d2_filter.check(w, np.stack([g, d2_filter.stop_traj(g, 0.0)]))
                    found = dict(seed=seed, kinds=k, tf=tf.tolist()); break
                if w.step(scen.expert_plan_s(w)):
                    break
            if found:
                break
    finally:
        scen.UNS_CTRL13 = old
    assert found and found['kinds'][0] == 'stop' and found['kinds'][1] == '', found
    return found


@test
def eval_paths_with_patch():
    """drive real episodes through scen_eval.run / maps / sim worlds with the r2 student and a random MM net, with and without M2."""
    import scen_eval
    student_s.patch_planners()
    cfg = dict(student_s.CFG); net = d2_model.StudentMM(mm=16, **cfg); A = torch.zeros(16, 8, 2)
    for k in range(1, 16):
        A[k, :, 0] = torch.linspace(0.5, 4, 8) * k * 0.7
    net.anchors.copy_(A); p = 'data/_test_mm2.pt'; torch.save(dict(state=net.state_dict(), cfg=dict(cfg, mm=16), max_obj=scen.MAX_OBJ), p)
    out = {}
    try:
        for mode in ('probe', 'm2'):
            d2_filter.STATS.update(calls=0, filtered=0, replaced=0, stop_used=0, none_safe=0)
            student_s.plan_s = d2_filter.make_plan_s(student_s.tokens_world, mode == 'm2')
            for name, ck in (('r2', '../drive_sim_r2/data/student_r2.pt'), ('mm_rand', p)):
                rows = []
                for fam, seed in (('uns', TSEED + 200), ('obs', TSEED + 201)):
                    r = scen_eval.run((fam, seed, False, False, ck)); rows.append((fam, r['out'], int(r['m']['steps'])))
                n = mdl.load_student(ck); gw = maps.GWorld(maps.random_map(TSEED + 202), TSEED + 202)
                for _ in range(60):
                    if gw.step(maps.plan_g(n, gw)):
                        break
                rows.append(('gworld', gw.step_i))
                out[f'{mode}/{name}'] = rows
            out[f'{mode}/stats'] = {k: d2_filter.STATS[k] for k in ('calls', 'filtered', 'replaced', 'stop_used', 'none_safe', 'zone_steps')}
    finally:
        os.remove(p)
    assert out['m2/stats']['filtered'] > 0
    return out


if __name__ == '__main__':
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), results=R, all_ok=all(v['ok'] for v in R.values())),
              open('logs/tests_phaseA.json', 'w'), indent=1, default=str)
    print('ALL_OK' if all(v['ok'] for v in R.values()) else 'SOME_FAILED', flush=True)
