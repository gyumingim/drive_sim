"""d2 M3 (ChauffeurNet-style) differentiable penalties, all in the EGO frame of the sample, torch, batched.

collision_pen(traj, exp, fut, fut_valid, fut_kind):
  ego footprint at each waypoint = 3 circles (-1.4, 0, +1.4 m along the local heading; heading from the waypoint displacement),
  other car = the same 3 circles on its ground-truth future pose, pedestrian = 1 point.
  penetration p = relu(R - min circle distance), R = 1.9 + 0.3 margin (cars, = sim collision radius sum + margin), 1.3 + 0.3 (peds).
  EXPERT-RELATIVE: penalty = relu(p(pred) - p(expert label)) -> never pushes away from what the expert itself does
  (ground-truth futures react to the logged ego, not to the label; this keeps the label the optimum).
  Agents that are behind the ego at t=0 and heading the same way (rear traffic, sim rule 'rear-ended = not ego fault') are ignored.
  Returned per sample: sum over agents of mean over valid horizons.
offroad_pen(traj, exp, lane_pts, lane_ok):
  distance of each waypoint to the nearest lane centerline segment (the 32 nearest lane chunks the model sees; drivable area =
  within TAU m of a lane centerline). penalty = relu(d(pred) - max(TAU, d(expert) + 0.5)), mean over waypoints."""
import torch

R_CAR, R_PED, MARGIN = 1.9, 1.3, 0.3
OFFS = (-1.4, 0.0, 1.4)
TAU = 2.0


def headings(traj, eps=1e-3):
    """traj (...,8,2) -> unit heading (...,8,2); waypoint k heading = normalize(p_k - p_{k-1} + 0.3 u_{k-1}), u_{-1} = +x."""
    u = torch.zeros_like(traj[..., 0, :]); u[..., 0] = 1.0
    prev = torch.zeros_like(traj[..., 0, :]); out = []
    for k in range(traj.shape[-2]):
        d = traj[..., k, :] - prev + 0.3 * u
        u = d / (d.norm(dim=-1, keepdim=True) + eps)
        out.append(u); prev = traj[..., k, :]
    return torch.stack(out, -2)


def circles(p, u):
    """p (...,2), u (...,2) -> (...,3,2)"""
    return torch.stack([p + o * u for o in OFFS], -2)


def _pen(traj, fut, fut_valid, fut_kind):
    """traj (B,8,2); fut (B,A,8,3); valid (B,A,8) bool; kind (B,A) -> penetration (B,A,8)"""
    u = headings(traj); ec = circles(traj, u)                                     # (B,8,3,2)
    fy = fut[..., 2]; fu = torch.stack([torch.cos(fy), torch.sin(fy)], -1)
    ped = (fut_kind == 2)[..., None, None, None]
    oc = circles(fut[..., :2], fu)                                                # (B,A,8,3,2)
    oc = torch.where(ped, fut[..., None, :2].expand_as(oc), oc)
    d = (ec[:, None, :, :, None, :] - oc[:, :, :, None, :, :]).norm(dim=-1)      # (B,A,8,3,3)
    dmin = d.flatten(-2).min(-1).values
    R = torch.where(fut_kind == 2, R_PED + MARGIN, R_CAR + MARGIN).to(traj.dtype)[..., None]
    return torch.relu(R - dmin) * fut_valid.to(traj.dtype)


def rear_mask(fut0_xy, fut0_yaw, kind):
    """agents at t+0.5 s behind the ego (x < -1.5) and roughly same heading (|dyaw| < 0.7) -> ignored (B,A) bool"""
    return (kind == 1) & (fut0_xy[..., 0] < -1.5) & (torch.cos(fut0_yaw) > 0.765)


def collision_pen(traj, exp, fut, fut_valid, fut_kind):
    """per-sample collision penalty (B,)."""
    ok = (fut_kind > 0) & ~rear_mask(fut[:, :, 0, :2], fut[:, :, 0, 2], fut_kind)
    v = fut_valid & ok[..., None]
    pp = _pen(traj, fut, v, fut_kind)
    with torch.no_grad():
        pe = _pen(exp, fut, v, fut_kind)
    ex = torch.relu(pp - pe) * v.to(traj.dtype)
    nv = v.to(traj.dtype).sum(-1).clamp(min=1.0)
    return (ex.sum(-1) / nv).sum(-1)


def seg_dist(P, A, B_):
    """P (B,T,2), segments A,B_ (B,S,2) -> min distance (B,T)"""
    ab = B_ - A                                                                    # (B,S,2)
    ap = P[:, :, None, :] - A[:, None]                                             # (B,T,S,2)
    t = ((ap * ab[:, None]).sum(-1) / (ab.pow(2).sum(-1)[:, None] + 1e-6)).clamp(0, 1)
    q = A[:, None] + t[..., None] * ab[:, None]
    return (P[:, :, None, :] - q).norm(dim=-1)


def lane_dist(traj, lane_pts, lane_ok):
    """traj (B,8,2); lane_pts (B,C,10,2) ego frame; lane_ok (B,C) -> (B,8) distance to the nearest centerline segment (1e3 if none)."""
    A = lane_pts[:, :, :-1].flatten(1, 2); Bp = lane_pts[:, :, 1:].flatten(1, 2)
    okk = lane_ok[:, :, None].expand(-1, -1, lane_pts.shape[2] - 1).flatten(1)
    d = seg_dist(traj, A, Bp)
    d = d.masked_fill(~okk[:, None, :], 1e3)
    return d.min(-1).values


def offroad_pen(traj, exp, lane_pts, lane_ok):
    dp = lane_dist(traj, lane_pts, lane_ok)
    with torch.no_grad():
        de = lane_dist(exp, lane_pts, lane_ok)
        thr = torch.maximum(torch.full_like(de, TAU), de + 0.5)
        has = (de < 100).to(traj.dtype)                                             # no lane at all near -> no penalty
    return (torch.relu(dp - thr) * has).mean(-1)


def lanes_from_tokens(lane_tok, lane_far, SC=30.0):
    """model lane tokens (B,32,24) [pts/SC flattened (20), type(3), route(1)] -> (B,32,10,2) meters, ok mask."""
    return lane_tok[..., :20].reshape(lane_tok.shape[0], lane_tok.shape[1], 10, 2) * SC, ~lane_far
