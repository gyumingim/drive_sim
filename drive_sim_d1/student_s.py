"""Scenario-interface student (model.Student(scen=True)) on every world type: sim.World (original map), maps.GWorld
(procedural / held-out maps) and scen.SWorld (special situations). Same tokens as training (train_s.tokens_s):
  ego  = [v/10 (signed), cmd one-hot(4: left, straight, right, turn-around), stopd/SC, own light one-hot(4: R, Y, G, none)]
  obj  = scen.build_tokens_s object tokens (none on the signalised maps -> one padded dummy token)
  lane/car/ped/sig = unchanged (maps.build_tokens_g / model.build_tokens)."""
import numpy as np
import torch
import torch.nn.functional as F
import sim, maps, scen
import model as mdl
import stopage

CFG = dict(d=64, layers=3, route_feat=False, view=90.0, max_cars=24, ped_r=60.0, perceived=True, scen=True, nav=True, sdone=True, aux=8)   # r2 recipe; d1 trainer adds ext=True (M1)
_M = {}


def cusp_feat(nav):
    """cyc10: signed along-track distance (m) from the ego to the end (cusp) of the current turn-around segment, in the driving
    direction at the segment end (+ = cusp ahead, - = driven past it), clipped to [-1, 1.5]; 0 outside 'man' mode.
    Derived from the stored nav vector (gear one-hot, end x/5, y/5 in the ego frame, cos/sin of the end driving heading in
    the ego frame; for reverse segments man_nav stores the CAR heading (= driving dir + pi) -> sign flip), so old data files work.
    rem (nav[6]) is index based and clipped at 0 -> it cannot tell 'at the cusp' from 'past it'; this feature can."""
    ex, ey = nav[:, 2] * 5, nav[:, 3] * 5
    proj = ex * nav[:, 4] + ey * nav[:, 5]
    sgn = nav[:, 0] - nav[:, 1]   # +1 forward segment, -1 reverse, 0 outside man mode
    return (sgn * proj).clamp(-1.0, 1.5)


def ego_tok(v, cmd, stopd, own, nav=None, sdone=None, cusp=False, sa=None):
    """(B,) tensors -> (B,10); with nav (B,7) (scen.man_nav: gear fwd/rev, segment end x/5, y/5, cos/sin dyaw, remaining m/5;
    zeros outside the turn-around) -> (B,17)."""
    t = torch.cat([(v.float() / 10).unsqueeze(1), F.one_hot(cmd.long(), 4).float(), (stopd.float() / mdl.SC).clamp(-1, 2).unsqueeze(1),
                   F.one_hot(own.long(), 4).float()], 1)
    if nav is not None:
        t = torch.cat([t, nav.float()], 1)
    if sdone is not None:
        t = torch.cat([t, sdone.float().view(-1, 1)], 1)
    if cusp:
        t = torch.cat([t, cusp_feat(nav.float()).view(-1, 1)], 1)
    if sa is not None:   # cyc13: ego 'seconds stopped' (stopage.py, normalised), last column
        t = torch.cat([t, sa.float().view(-1, 1)], 1)
    return t


def add_stopage(net, w, toks, b):
    """cyc13: online 'seconds stopped' -> car token column + ego token column (zeros for the control arm / stopage_zero)."""
    if not getattr(net, 'stopage', False):
        return
    cars = b['cars'][0].numpy(); cm = b['car_m'][0].numpy()
    ca, ea = stopage.online(w, cars, cm, float(b['ego'][0, 3]))
    if getattr(net, 'stopage_zero', False):
        ca, ea = np.zeros_like(ca), 0.0
    K = toks['car'].shape[1]
    col = torch.zeros(1, K, 1); col[0, :min(K, len(ca)), 0] = torch.from_numpy(np.asarray(ca[:K], np.float32))
    toks['car'] = torch.cat([toks['car'], col], -1)
    toks['ego'] = torch.cat([toks['ego'], torch.tensor([[[float(ea)]]])], -1)


def add_ext(net, w, toks):
    """d1 M1: blinker / arrival-order extras (d1world.ext_feats) appended as the last car / ego columns."""
    if not getattr(net, 'ext', False):
        return
    import d1world
    import d1gen
    ids = d1world.car_ids(w) if isinstance(w, scen.SWorld) else d1gen.car_ids_map(w)
    ce, ee = d1world.ext_feats(w, ids)
    K = toks['car'].shape[1]; col = torch.zeros(1, K, ce.shape[1]); col[0, :min(K, len(ce))] = torch.from_numpy(ce[:K])
    toks['car'] = torch.cat([toks['car'], col], -1)
    toks['ego'] = torch.cat([toks['ego'], torch.from_numpy(ee).view(1, 1, -1)], -1)


def _nav0(net, B):
    return torch.zeros(B, 7) if getattr(net, 'nav', False) else None


def _sd0(net, B):
    return torch.zeros(B) if getattr(net, 'sdone', False) else None


def obj_tok(ego, objs, obj_m):
    """ego (B,4) world, objs (B,K,7) world [x,y,yaw,L,W,kind,val], obj_m (B,K) -> tokens (B,K,14), pad (B,K)."""
    yaw = ego[:, 2]; c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
    dx = objs[..., 0] - ego[:, 0:1]; dy = objs[..., 1] - ego[:, 1:2]
    px = c * dx + s * dy; py = -s * dx + c * dy; dyaw = objs[..., 2] - yaw.unsqueeze(1)
    t = torch.cat([(px / mdl.SC).unsqueeze(-1), (py / mdl.SC).unsqueeze(-1), torch.cos(dyaw).unsqueeze(-1), torch.sin(dyaw).unsqueeze(-1),
                   objs[..., 3:5] / 5.0, F.one_hot(objs[..., 5].long(), 7).float(), objs[..., 6:7] / 10.0], -1)
    return t, obj_m < 0.5


def _no_obj(toks, pad):
    B = toks['ego'].shape[0]
    toks['obj'] = torch.zeros(B, 1, mdl.D_OBJ); pad['obj'] = torch.ones(B, 1, dtype=torch.bool)


def tokens_world(net, w):
    if isinstance(w, scen.SWorld):
        if w.mp.name not in _M or _M[w.mp.name]['route_mask'].shape[0] <= w.route.id:
            # cyc9 fix: a roundabout 'one more lap' adds a path after the map tensors were cached -> rebuild (was IndexError)
            if len(_M) > 20:
                _M.clear()
            _M[w.mp.name] = scen.map_tensors_s(w.mp)
        M = _M[w.mp.name]; b = scen.batch_s(w, M, getattr(net, 'max_obj', None) or scen.MAX_OBJ)
        toks, pad = scen._base_tokens(b, M, net.view + 20)
        nav = torch.from_numpy(scen.man_nav(w)).unsqueeze(0) if getattr(net, 'nav', False) else None
        sd = torch.tensor([scen.stop_done(w)]) if getattr(net, 'sdone', False) else None
        toks['ego'] = ego_tok(b['ego'][:, 3], b['cmd'], b['stopd'], b['own'], nav, sd, getattr(net, 'cusp', False)).unsqueeze(1)
        toks['obj'], pad['obj'] = obj_tok(b['ego'], b['objs'], b['obj_m'])
        add_stopage(net, w, toks, b); add_ext(net, w, toks)
    elif isinstance(w, maps.GWorld):
        b = maps.batch_g(net, w)
        toks, pad = maps.build_tokens_g(b, maps.map_tensors(w.mp), sig_range=net.view + 20)
        toks['ego'] = ego_tok(b['ego'][:, 3], b['cmd'], b['stopd'], b['own'], _nav0(net, 1), _sd0(net, 1), getattr(net, 'cusp', False)).unsqueeze(1); _no_obj(toks, pad)
        add_stopage(net, w, toks, b); add_ext(net, w, toks)
    else:   # original map (sim.World)
        b = mdl.obs_to_batch(mdl.observe_for(net, w), mdl.stop_dist(w.route.id, w.ego['s']))
        toks, pad = mdl.build_tokens(b, route_feat=False, sig_range=net.view + 20)
        route = b['route'].long(); lights = b['lights'].long(); B = route.shape[0]
        own = torch.where((route % 3) == 0, lights[torch.arange(B), route // 3, 1], lights[torch.arange(B), route // 3, 0])
        toks['ego'] = ego_tok(b['ego'][:, 3], route % 3, b['stopd'], own, _nav0(net, B), _sd0(net, B), getattr(net, 'cusp', False)).unsqueeze(1); _no_obj(toks, pad)
        add_stopage(net, w, toks, b); add_ext(net, w, toks)
    return toks, pad


def plan_s(net, w):
    with torch.no_grad():
        toks, pad = tokens_world(net, w)
        return net(toks, pad)[0].numpy().astype(np.float64)


def plan_any(net, w):
    """Dispatch: scen students use plan_s, old students the original planners."""
    if getattr(net, 'scen', False):
        return plan_s(net, w)
    if isinstance(w, scen.SWorld):
        raise ValueError('old-interface student cannot drive scenario worlds')
    return maps.plan_g(net, w) if isinstance(w, maps.GWorld) else mdl.plan_for(net, w)


def patch_planners():
    """Make eval.py / eval_maps.py (night_eval jobs) drive scen students: they call model.plan_for / maps.plan_g."""
    if getattr(maps, '_scen_patched', False):
        return
    old_g, old_f = maps.plan_g, mdl.plan_for
    maps.plan_g = lambda net, w: plan_s(net, w) if getattr(net, 'scen', False) else old_g(net, w)
    mdl.plan_for = lambda net, w: plan_s(net, w) if getattr(net, 'scen', False) else old_f(net, w)
    maps._scen_patched = True


def warm_start(net, path):
    """Copy every tensor whose shape matches; the ego input layer is copied column-wise (old 8 -> new 10 dims, the two new
    one-hot columns 'turn-around' and 'no signal' keep their fresh init); everything else stays freshly initialised."""
    src = torch.load(path, map_location='cpu')['state']; dst = net.state_dict()
    copied, partial, reinit = [], [], []
    for k, v in dst.items():
        if getattr(net, 'stopage', False) and k in ('emb.ego.0.weight', 'emb.car.0.weight') and k in src and src[k].shape[1] == v.shape[1] - 1:
            nv = torch.zeros_like(v); nv[:, :-1] = src[k]; dst[k] = nv   # cyc13: new 'seconds stopped' column zero -> identical output
            partial.append(k + f' (cols 0-{src[k].shape[1] - 1} copied; stopage col {v.shape[1] - 1} zero -> identical output)'); continue
        if k in src and src[k].shape == v.shape:
            dst[k] = src[k].clone(); copied.append(k)
        elif k == 'emb.ego.0.weight' and k in src and src[k].shape[1] == 18 and v.shape[1] == 19:   # cyc10: + cusp column (zero)
            nv = torch.zeros_like(v); nv[:, :18] = src[k]; dst[k] = nv
            partial.append(k + ' (cols 0-17 copied; cusp col 18 zero -> identical output)')
        elif k == 'emb.ego.0.weight' and k in src and src[k].shape[1] in (10, 17) and v.shape[1] == 18:
            nv = torch.zeros_like(v); nv[:, :src[k].shape[1]] = src[k]; dst[k] = nv
            partial.append(k + f' (cols 0-{src[k].shape[1] - 1} copied; new cols zero -> identical output while they are 0)')
        elif k == 'emb.ego.0.weight' and k in src and src[k].shape[1] == 10 and v.shape[1] == 17:
            nv = torch.zeros_like(v); nv[:, :10] = src[k]; dst[k] = nv
            partial.append(k + ' (cols 0-9 from the scen student; 7 nav cols zero -> identical output while nav = 0)')
        elif k == 'emb.ego.0.weight' and k in src and src[k].shape[1] == 8 and v.shape[1] == 10:
            nv = v.clone(); nv[:, [0, 1, 2, 3, 5, 6, 7, 8]] = src[k]; dst[k] = nv
            partial.append(k + ' (cols 0-3,5-8 from r4; cmd=turn-around col 4 and own=none col 9 new)')
        else:
            reinit.append(k)
    net.load_state_dict(dst)
    return dict(copied=len(copied), partial=partial, reinit=reinit)
