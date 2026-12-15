"""Student: object-list tokens in EGO frame -> small transformer encoder -> 8 waypoints (0.5 s .. 4 s).
Raw observations are stored in world frame (sim.observe); tokens are built here in torch, batched."""
import math
import numpy as np
import torch
import torch.nn as nn
import sim

SC = 30.0  # position scale (m)
_lp, _lt, _lm = sim.lane_chunks()
LANE_PTS = torch.tensor(_lp)                    # (C,10,2)
LANE_TYPE = torch.nn.functional.one_hot(torch.tensor(_lt), 3).float()  # (C,3)
ROUTE_MASK = torch.tensor(_lm)                  # (12,C)
# 8 signal tokens: per approach, through-lane stop point (main head) and pocket stop point (left arrow head)
_sp, _sh, _sl = [], [], []
for a in range(4):
    for turn, is_left in ((1, 0.0), (0, 1.0)):
        r = sim.ROUTES[a * 3 + turn]
        _sp.append(r.pos(r.s_stop)); _sh.append(sim.APPROACH_HEAD[a]); _sl.append(is_left)
SIG_POS = torch.tensor(np.array(_sp), dtype=torch.float32)   # (8,2)
SIG_HEAD = torch.tensor(_sh, dtype=torch.float32)
SIG_LEFT = torch.tensor(_sl, dtype=torch.float32)
D_IN = dict(ego=8, lane=24, car=5, ped=4, sig=8)
D_OBJ = 14   # scen interface: static-object token size
# route-ahead points (navigation polyline) for the optional ego feature: arc offsets from the ego's projected s
ROUTE_AHEAD = torch.tensor([0.0, 4.0, 8.0, 14.0, 20.0, 30.0])
_nmax = max(r.n for r in sim.ROUTES)
ROUTE_PTS = torch.tensor(np.stack([np.concatenate([r.pts, np.repeat(r.pts[-1:], _nmax - r.n, 0)]) for r in sim.ROUTES]), dtype=torch.float32)
ROUTE_N = torch.tensor([r.n for r in sim.ROUTES])
ROUTE_STOP = torch.tensor([r.s_stop for r in sim.ROUTES], dtype=torch.float32)
MAX_LANES = 32


def stop_dist(route_id, s):
    """Signed distance from ego front to its stop line along the route (m)."""
    r = sim.ROUTES[int(route_id)]
    return r.s_stop - (s + sim.CAR_L / 2)


def to_ego(P, ex, ey, c, s):
    """P (...,2) world, ego pose tensors broadcastable -> ego frame."""
    dx = P[..., 0] - ex; dy = P[..., 1] - ey
    return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)


def build_tokens(b, noise=0.0, drop=0.0, route_feat=False, sig_range=80.0, speed_noise=0.0, speed_drop=0.0):
    """b: dict of tensors with batch dim B: ego(B,4) route(B,) cars(B,16,4) car_m peds(B,8,4) ped_m lights(B,4,2) stopd(B,)
    Returns tokens dict and key-padding masks."""
    ego = b['ego']; B = ego.shape[0]
    ex, ey, yaw, v = ego[:, 0], ego[:, 1], ego[:, 2], ego[:, 3]
    v_in = v
    if speed_noise > 0:   # training only: weaken the 'my speed predicts my plan' shortcut
        v_in = (v + speed_noise * torch.randn_like(v)).clamp(min=0)
    if speed_drop > 0:
        v_in = torch.where(torch.rand_like(v) < speed_drop, torch.full_like(v, -1.0), v_in)   # -1 = unknown
    c, s = torch.cos(yaw), torch.sin(yaw)
    E = lambda P: to_ego(P, ex.view(-1, *([1] * (P.dim() - 2))), ey.view(-1, *([1] * (P.dim() - 2))),
                         c.view(-1, *([1] * (P.dim() - 2))), s.view(-1, *([1] * (P.dim() - 2))))
    route = b['route'].long()
    cmd = torch.nn.functional.one_hot(route % 3, 3).float()
    lights = b['lights'].long()                                       # (B,4,2) [main,left]
    own = torch.where((route % 3) == 0, lights[torch.arange(B), route // 3, 1], lights[torch.arange(B), route // 3, 0])
    ego_tok = torch.cat([(v_in / 10).unsqueeze(1), cmd, (b['stopd'] / SC).clamp(-1, 2).unsqueeze(1),
                         torch.nn.functional.one_hot(own, 3).float()], 1)
    if route_feat:   # explicit nav polyline ahead in ego frame (lateral offsets in meters/5 so 1 m is visible)
        s_ego = ROUTE_STOP[route] - b['stopd'] - sim.CAR_L / 2
        ii = ((s_ego.unsqueeze(1) + ROUTE_AHEAD.unsqueeze(0)) / sim.RES).round().long()
        ii = torch.minimum(ii.clamp(min=0), (ROUTE_N[route] - 1).unsqueeze(1))
        rp = E(ROUTE_PTS[route.unsqueeze(1), ii])                   # (B,6,2)
        ego_tok = torch.cat([ego_tok, rp[..., 0] / SC, rp[..., 1] / 5.0], 1)
    # lanes
    lp = E(LANE_PTS.unsqueeze(0).expand(B, -1, -1, -1))              # (B,C,10,2)
    dmin = lp.norm(dim=-1).min(-1).values                                # (B,C)
    lane_tok = torch.cat([(lp / SC).flatten(2), LANE_TYPE.unsqueeze(0).expand(B, -1, -1),
                          ROUTE_MASK[route].unsqueeze(-1)], -1)
    near = dmin.topk(MAX_LANES, dim=1, largest=False).indices           # keep the nearest chunks only
    lane_tok = torch.gather(lane_tok, 1, near.unsqueeze(-1).expand(-1, -1, lane_tok.shape[-1]))
    lane_far = torch.gather(dmin, 1, near) > 60
    # cars
    cars = b['cars'].clone(); cm = b['car_m'].clone()
    peds = b['peds'].clone(); pm = b['ped_m'].clone()
    if noise > 0:
        cars[..., :2] += noise * torch.randn_like(cars[..., :2]); peds[..., :2] += noise * torch.randn_like(peds[..., :2])
    if drop > 0:
        cm = cm * (torch.rand_like(cm) > drop).float(); pm = pm * (torch.rand_like(pm) > drop).float()
    cp = E(cars[..., :2]); dyaw = cars[..., 2] - yaw.unsqueeze(1)
    car_tok = torch.cat([cp / SC, torch.cos(dyaw).unsqueeze(-1), torch.sin(dyaw).unsqueeze(-1), (cars[..., 3:4] / 10)], -1)
    pp = E(peds[..., :2])
    pv = torch.stack([c.unsqueeze(1) * peds[..., 2] + s.unsqueeze(1) * peds[..., 3],
                      -s.unsqueeze(1) * peds[..., 2] + c.unsqueeze(1) * peds[..., 3]], -1)
    ped_tok = torch.cat([pp / SC, pv / 2], -1)
    # signals
    sp = E(SIG_POS.unsqueeze(0).expand(B, -1, -1))
    sh = SIG_HEAD.unsqueeze(0) - yaw.unsqueeze(1)
    scol = torch.stack([lights[:, a, k] for a in range(4) for k in (0, 1)], 1)   # (B,8)
    sig_tok = torch.cat([sp / SC, torch.cos(sh).unsqueeze(-1), torch.sin(sh).unsqueeze(-1),
                         torch.nn.functional.one_hot(scol, 3).float(), SIG_LEFT.view(1, -1, 1).expand(B, -1, -1)], -1)
    sig_far = sp.norm(dim=-1) > sig_range
    toks = dict(ego=ego_tok.unsqueeze(1), lane=lane_tok, car=car_tok, ped=ped_tok, sig=sig_tok)
    pad = dict(ego=torch.zeros(B, 1, dtype=torch.bool), lane=lane_far, car=cm < 0.5, ped=pm < 0.5, sig=sig_far)
    return toks, pad


class Student(nn.Module):
    def __init__(self, d=64, layers=3, heads=4, ff=128, route_feat=False, view=60.0, max_cars=16, ped_r=50.0, perceived=False, scen=False, nav=False, sdone=False, aux=0, cusp=False, stopage=False, stopage_zero=False, pred=0, ext=False):
        super().__init__()
        self.ext = ext   # d1 M1: + 5 car dims (blinker one-hot, arrived bit, arrival age) + 2 ego dims (own arrived bit, age), last columns
        self.pred = pred   # d1: future-position aux head on the car tokens (+1 s, +2 s; training signal only, the plan never reads it)
        self.stopage, self.stopage_zero = stopage, stopage_zero   # cyc13: + 1 car dim and + 1 ego dim 'seconds stopped' (stopage.py); _zero -> fed as 0 (control arm)
        self.cusp = cusp   # cyc10: + 1 ego dim (signed along-track distance to the current turn-around segment end, student_s.cusp_feat)
        self.route_feat, self.scen, self.nav, self.sdone, self.aux = route_feat, scen, nav, sdone, aux
        self.view, self.max_cars, self.ped_r, self.perceived = view, max_cars, ped_r, perceived   # observation settings it was trained with
        # scen=True (special-situation interface, scen.build_tokens_s): ego token 10 dims (cmd 4 classes incl. turn-around,
        # own light 4 classes incl. 'no signal', signed speed) + 'obj' tokens (static objects, 14 dims). Old checkpoints: scen=False.
        dims = dict(D_IN); dims['ego'] = (10 if scen else D_IN['ego']) + (12 if route_feat else 0) + (7 if nav else 0) + (1 if sdone else 0) + (1 if cusp else 0) + (1 if stopage else 0)   # nav: scen.man_nav (s4); cusp: cyc10; stopage: cyc13
        if stopage:
            dims['car'] = D_IN['car'] + 1
        if ext:
            dims['car'] = dims['car'] + 5; dims['ego'] = dims['ego'] + 2
        if scen:
            dims['obj'] = D_OBJ
        self.keys = list(dims)
        self.emb = nn.ModuleDict({k: nn.Sequential(nn.Linear(n, d), nn.ReLU(), nn.Linear(d, d)) for k, n in dims.items()})
        self.type_emb = nn.ParameterDict({k: nn.Parameter(torch.randn(d) * 0.02) for k in self.keys})
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 16))
        if aux:   # s7: auxiliary maneuver-phase classifier on the ego summary token (training signal only; the plan does not read it)
            self.aux_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, aux))
        if pred:
            self.pred_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, toks, pad, with_aux=False, with_pred=False):
        xs, ms = [], []
        for k in self.keys:
            xs.append(self.emb[k](toks[k]) + self.type_emb[k]); ms.append(pad[k])
        h = self.enc(torch.cat(xs, 1), src_key_padding_mask=torch.cat(ms, 1))
        plan = self.head(h[:, 0]).view(-1, 8, 2) * 10.0   # meters, ego frame
        if with_pred:   # d1: (B, K_car, 4) predicted car positions at +1 s / +2 s, ego frame / SC
            c0 = sum(x.shape[1] for k, x in zip(self.keys, xs) if self.keys.index(k) < self.keys.index('car')); nc = toks['car'].shape[1]
            pr = self.pred_head(h[:, c0:c0 + nc]) if self.pred else None
            return plan, (self.aux_head(h[:, 0]) if self.aux else None), pr
        if with_aux:
            return plan, (self.aux_head(h[:, 0]) if self.aux else None)
        return plan


def obs_to_batch(o, stopd):
    """Single sim.observe() dict -> batch of 1 tensors."""
    b = {k: torch.as_tensor(np.asarray(v)).unsqueeze(0) for k, v in o.items()}
    b['stopd'] = torch.tensor([stopd], dtype=torch.float32)
    for k in ('ego', 'cars', 'car_m', 'peds', 'ped_m'):
        b[k] = b[k].float()
    return b


def observe_for(net, w):
    """sim.observe with the view settings the given model was trained with."""
    return sim.observe(w, car_r=net.view, max_cars=net.max_cars, ped_r=net.ped_r, perceived=net.perceived)


def plan_for(net, w):
    """Student plan (8x2 ego frame, numpy) for the current world state."""
    b = obs_to_batch(observe_for(net, w), stop_dist(w.route.id, w.ego['s']))
    with torch.no_grad():
        toks, pad = build_tokens(b, route_feat=net.route_feat, sig_range=net.view + 20)
        return net(toks, pad)[0].numpy().astype(np.float64)


def load_student(path):
    c = torch.load(path, map_location='cpu')
    net = Student(**c['cfg']); net.load_state_dict(c['state']); net.eval()
    net.max_obj = c.get('max_obj', 24) if c['cfg'].get('scen') else None   # scen students: object-token count they were trained with
    return net
