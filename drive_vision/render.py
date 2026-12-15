"""Tiny numpy ray-caster for the toy intersection (sim_snapshot.py).
Per pixel: ray vs ground plane (analytic road texture) and vs oriented boxes (cars, peds, signal poles/heads),
nearest hit wins (= z-buffer). Lit/unlit lamps are depth-tested screen-space discs (min radius ~1 px = bloom).
Frames: ego X forward, Y left, Z up. Camera (OpenCV): x right, y down, z forward. Depth = camera-z.
"""
import math
import numpy as np
import sim_snapshot as sim

W_IMG, H_IMG = 192, 112
CAM_Z = 1.5
# name, yaw (deg, CCW from ego forward), horizontal FOV (deg), mount x, y (ego frame)
CAMS = [('front', 0, 70, 1.6, 0.0), ('front_left', 55, 70, 1.4, 0.5), ('front_right', -55, 70, 1.4, -0.5),
        ('back', 180, 110, -1.8, 0.0), ('back_left', 110, 70, -1.2, 0.5), ('back_right', -110, 70, -1.2, -0.5)]
CAM_NAMES = [c[0] for c in CAMS]

SKY_TOP, SKY_HOR = np.array([0.45, 0.62, 0.86]), np.array([0.86, 0.90, 0.95])
C_GROUND, C_WALK, C_ROAD = np.array([0.70, 0.74, 0.66]), np.array([0.86, 0.86, 0.85]), np.array([0.42, 0.43, 0.45])
C_WHITE, C_YEL = np.array([0.95, 0.95, 0.95]), np.array([0.90, 0.72, 0.12])
C_CAR, C_CABIN, C_PED = np.array([0.82, 0.83, 0.85]), np.array([0.30, 0.34, 0.40]), np.array([0.85, 0.35, 0.20])
C_TAIL = np.array([0.75, 0.12, 0.12])
C_POLE, C_HEAD =np.array([0.50, 0.52, 0.55]), np.array([0.14, 0.15, 0.17])
LAMP_ON = [np.array([0.25, 0.95, 0.40]), np.array([1.0, 0.85, 0.15]), np.array([1.0, 0.22, 0.20])]  # by sim color G,Y,R
LAMP_OFF = np.array([0.25, 0.27, 0.30])
SUN = np.array([0.35, 0.25, 0.90]); SUN = SUN / np.linalg.norm(SUN)
PED_ID0 = 100000
SW = 3.0


def intrinsics(fov_deg, W=W_IMG, H=H_IMG):
    f = (W / 2) / math.tan(math.radians(fov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def cam_axes(yaw_deg):
    """Rotation rows = camera right, down, forward in ego frame."""
    p = math.radians(yaw_deg)
    fwd = np.array([math.cos(p), math.sin(p), 0.0]); right = np.array([math.sin(p), -math.cos(p), 0.0])
    return np.stack([right, np.array([0, 0, -1.0]), fwd])


def rig():
    """List of dicts with K (3x3), R (cam<-ego, 3x3), t (camera center in ego frame)."""
    out = []
    for name, yaw, fov, mx, my in CAMS:
        out.append(dict(name=name, K=intrinsics(fov), R=cam_axes(yaw), t=np.array([mx, my, CAM_Z]), fov=fov, yaw=yaw))
    return out


RIG = rig()


# ---------------- static scene ----------------
def _leg_segments():
    """Marking segments in a leg frame (d = distance from center against travel, o = right offset): (d0,o0,d1,o1,width,color)."""
    Hh, L, RH = sim.H, sim.LEG, sim.ROAD_HALF
    P, T = Hh + sim.POCKET, Hh + sim.POCKET + sim.TAPER
    cw0, cw1 = sim.CW_C - 1.5, sim.CW_C + 1.5
    s = [(Hh + .5, -1.62, L, -1.62, .12, 1), (Hh + .5, -1.88, L, -1.88, .12, 1), (T, 1.75, L, 1.75, .12, 1), (T, 1.75, P, -1.75, .12, 1)]
    d = T + 3
    while d < L - 3:
        s.append((d, -1.6, d + 2.6, 1.6, .1, 1)); d += 6
    s.append((sim.S_STOP_D, 1.75, sim.S_STOP_D + 18, 1.75, .13, 0))
    d = sim.S_STOP_D + 18
    while d < P:
        s.append((d, 1.75, min(d + 4, P), 1.75, .13, 0)); d += 9
    s += [(Hh + .5, RH - .25, L, RH - .25, .12, 0), (Hh + .5, -RH + .25, L, -RH + .25, .12, 0)]
    s.append((sim.S_STOP_D, -1.75, sim.S_STOP_D, RH - .1, .45, 0))
    o = -RH + .5
    while o <= RH - .4:
        s.append((cw0, o, cw1, o, .55, 0)); o += 1.1
    return np.array(s, float)


SEGS = _leg_segments()
LEG_U = [np.array([math.cos(t), math.sin(t)]) for t in sim.APPROACH_HEAD]
LEG_R = [np.array([math.sin(t), -math.cos(t)]) for t in sim.APPROACH_HEAD]


def ground_color(x, y):
    """Analytic ground texture at world points (N,) -> (N,3)."""
    Hh, L, RH = sim.H, sim.LEG, sim.ROAD_HALF
    ax, ay = np.abs(x), np.abs(y)
    col = np.tile(C_GROUND, (len(x), 1))
    walk = ((ax < RH + SW) & (ay < L)) | ((ay < RH + SW) & (ax < L))
    road = ((ax < RH) & (ay < L)) | ((ay < RH) & (ax < L)) | ((ax < Hh) & (ay < Hh))
    col[walk] = C_WALK; col[road] = C_ROAD
    P = np.stack([x, y], 1)
    for a in range(4):
        d = -(P @ LEG_U[a]); o = P @ LEG_R[a]
        m = (d > Hh) & (np.abs(o) < RH + 0.1) & (d < L)
        if not m.any():
            continue
        idx = np.where(m)[0]; dd, oo = d[idx], o[idx]
        for d0, o0, d1, o1, wdt, c in SEGS:
            vx, vy = d1 - d0, o1 - o0; l2 = vx * vx + vy * vy
            if l2 < 1e-9:
                continue
            tt = np.clip(((dd - d0) * vx + (oo - o0) * vy) / l2, 0, 1)
            hit = (dd - d0 - tt * vx) ** 2 + (oo - o0 - tt * vy) ** 2 < (wdt / 2) ** 2
            if hit.any():
                col[idx[hit]] = C_YEL if c else C_WHITE
    return col


def signal_boxes():
    """Static boxes (cx, cy, yaw, hl, hw, z0, z1, color, id=-1) + lamp anchors per approach."""
    boxes, heads = [], []
    RH = sim.ROAD_HALF
    for a in range(4):
        u, r = LEG_U[a], LEG_R[a]; yaw = sim.APPROACH_HEAD[a]
        pt = lambda d, o: -d * u + o * r
        dFar = -(sim.CW_C + 1.5 + 1.8); oPole = RH + 1.4; hArm = 5.6; armLen = oPole + 1.2
        p = pt(dFar, oPole); boxes.append((p[0], p[1], yaw, .13, .13, 0.0, hArm + .3, C_POLE, -1))
        p = pt(dFar, oPole - armLen / 2); boxes.append((p[0], p[1], yaw, .08, armLen / 2, hArm - .08, hArm + .08, C_POLE, -1))
        hz = hArm - .45
        for kind, o_h in (('main', sim.LO), ('left', 0.0)):
            p = pt(dFar, o_h); boxes.append((p[0], p[1], yaw, .17, .625, hz - .21, hz + .21, C_HEAD, -1))
            lamps = [np.array([*pt(dFar + .2, o_h + do), hz]) for do in (-.4, 0.0, .4)]   # red, yellow, green (driver's left->right)
            heads.append(dict(a=a, kind=kind, lamps=lamps, face=-u))
    return boxes, heads


SIG_BOXES, SIG_HEADS = signal_boxes()


def dynamic_boxes(w, ego_xy, max_r=110.0):
    out = []
    for c in w.cars:
        if math.hypot(c['p'][0] - ego_xy[0], c['p'][1] - ego_xy[1]) > max_r:
            continue
        x, y, yaw = c['p'][0], c['p'][1], c['yaw']
        out.append((x, y, yaw, sim.CAR_L / 2, sim.CAR_W / 2, 0.25, 1.05, C_CAR, c['id']))
        bx, by = x - 0.3 * math.cos(yaw), y - 0.3 * math.sin(yaw)
        out.append((bx, by, yaw, 1.25, 0.85, 1.05, 1.55, C_CABIN, c['id']))
        tx, ty = x - (sim.CAR_L / 2 + 0.02) * math.cos(yaw), y - (sim.CAR_L / 2 + 0.02) * math.sin(yaw)
        out.append((tx, ty, yaw, 0.04, 0.8, 0.6, 0.9, C_TAIL, c['id']))     # red tail-light strip: front/back cue
    for p in w.peds:
        if math.hypot(p['p'][0] - ego_xy[0], p['p'][1] - ego_xy[1]) > max_r:
            continue
        yaw = math.atan2(p['vel'][1], p['vel'][0])
        out.append((p['p'][0], p['p'][1], yaw, .22, .28, 0.0, 1.75, C_PED, PED_ID0 + p['id']))
    return out


# ---------------- core ray casting ----------------
def cam_world(cam, ego):
    """Camera center (3,) and rotation rows (3,3: right, down, fwd) in world frame for ego pose (x,y,yaw)."""
    ex, ey, eyaw = ego
    c, s = math.cos(eyaw), math.sin(eyaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])         # ego -> world
    center = np.array([ex, ey, 0.0]) + Rz @ cam['t']
    axes = (Rz @ cam['R'].T).T
    return center, axes


def render_cam(cam, ego, boxes, lights=None):
    """Returns rgb (H,W,3) float, depth (H,W), ids (H,W) int (-2 sky/ground, -1 static, else object id)."""
    Hh, Ww = H_IMG, W_IMG
    K = cam['K']; f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    O, A = cam_world(cam, ego)
    uu, vv = np.meshgrid(np.arange(Ww) + 0.5, np.arange(Hh) + 0.5)
    D = ((uu - cx) / f)[..., None] * A[0] + ((vv - cy) / f)[..., None] * A[1] + A[2]     # (H,W,3), cam-z component = 1
    D = D.reshape(-1, 3)
    n = len(D)
    depth = np.full(n, np.inf); ids = np.full(n, -2, np.int64); rgb = np.zeros((n, 3))
    # sky
    el = np.clip(D[:, 2] / np.linalg.norm(D, axis=1), -1, 1)
    k = np.clip(el / 0.5, 0, 1)[:, None]
    rgb[:] = SKY_HOR * (1 - k) + SKY_TOP * k
    # ground
    g = D[:, 2] < -1e-6
    tg = np.where(g, -O[2] / np.where(g, D[:, 2], -1), np.inf)
    g &= tg < 400
    gi = np.where(g)[0]
    if len(gi):
        gx = O[0] + tg[gi] * D[gi, 0]; gy = O[1] + tg[gi] * D[gi, 1]
        gc = ground_color(gx, gy)
        fog = np.clip((tg[gi] - 80) / 220, 0, 0.6)[:, None]      # light haze far away
        rgb[gi] = gc * (1 - fog) + SKY_HOR * fog
        depth[gi] = tg[gi]
    # boxes
    allb = list(boxes) + SIG_BOXES
    for (bx, by, byaw, hl, hw, z0, z1, col, oid) in allb:
        # screen-space bounding rect from the 8 corners
        cb, sb = math.cos(byaw), math.sin(byaw)
        cor = np.array([[bx + i * hl * cb - j * hw * sb, by + i * hl * sb + j * hw * cb, z]
                        for i in (-1, 1) for j in (-1, 1) for z in (z0, z1)])
        pc = (cor - O) @ A.T                                    # camera coords
        if (pc[:, 2] <= 0.05).all():
            continue
        if (pc[:, 2] > 0.05).all():
            us = f * pc[:, 0] / pc[:, 2] + cx; vs = f * pc[:, 1] / pc[:, 2] + cy
            u0, u1 = int(max(0, math.floor(us.min()))), int(min(Ww, math.ceil(us.max()) + 1))
            v0, v1 = int(max(0, math.floor(vs.min()))), int(min(Hh, math.ceil(vs.max()) + 1))
            if u0 >= u1 or v0 >= v1:
                continue
            pix = (np.arange(v0, v1)[:, None] * Ww + np.arange(u0, u1)[None]).ravel()
        else:
            pix = np.arange(n)
        d = D[pix]
        ox, oy, oz = O[0] - bx, O[1] - by, O[2]
        lx, ly = cb * ox + sb * oy, -sb * ox + cb * oy
        dx = cb * d[:, 0] + sb * d[:, 1]; dy = -sb * d[:, 0] + cb * d[:, 1]; dz = d[:, 2]
        tmin = np.full(len(pix), -np.inf); tmax = np.full(len(pix), np.inf); ax_ = np.zeros(len(pix), np.int64)
        sgn = np.zeros(len(pix))
        for k_, (o_, dd, lo, hi) in enumerate(((lx, dx, -hl, hl), (ly, dy, -hw, hw), (oz, dz, z0, z1))):
            par = np.abs(dd) < 1e-12
            dds = np.where(par, 1e-12, dd)
            t1 = (lo - o_) / dds; t2 = (hi - o_) / dds
            tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
            if par.any():
                inside = (o_ >= lo) & (o_ <= hi)
                tn = np.where(par, -np.inf if inside else np.inf, tn); tf = np.where(par, np.inf if inside else -np.inf, tf)
            upd = tn > tmin
            ax_ = np.where(upd, k_, ax_); sgn = np.where(upd, -np.sign(dds), sgn); tmin = np.where(upd, tn, tmin)
            tmax = np.minimum(tmax, tf)
        hit = (tmin <= tmax) & (tmin > 0.05) & (tmin < depth[pix])
        if not hit.any():
            continue
        hp = pix[hit]; axh = ax_[hit]; sg = sgn[hit]
        nl = np.zeros((len(hp), 3)); nl[np.arange(len(hp)), axh] = sg
        nw = np.stack([cb * nl[:, 0] - sb * nl[:, 1], sb * nl[:, 0] + cb * nl[:, 1], nl[:, 2]], 1)
        shade = 0.55 + 0.45 * np.clip(nw @ SUN, 0, 1)
        rgb[hp] = col[None] * shade[:, None]
        depth[hp] = tmin[hit]; ids[hp] = oid
    rgb = rgb.reshape(Hh, Ww, 3); depth = depth.reshape(Hh, Ww); ids = ids.reshape(Hh, Ww)
    if lights is not None:
        _draw_lamps(rgb, depth, O, A, f, cx, cy, lights)
    return rgb, depth, ids


def _draw_lamps(rgb, depth, O, A, f, cx, cy, lights):
    Hh, Ww = rgb.shape[:2]
    for h in SIG_HEADS:
        main, left = lights[h['a']]
        col = main if h['kind'] == 'main' else left
        on_idx = {sim.RED: 0, sim.YELLOW: 1, sim.GREEN: 2}[col]
        for i, L in enumerate(h['lamps']):
            pc = A @ (L - O)
            if pc[2] < 0.5:
                continue
            view = (O - L); view = view / np.linalg.norm(view)
            facing = view[:2] @ h['face']
            if facing < 0.15:                         # lamps only visible from the front
                continue
            u = f * pc[0] / pc[2] + cx; v = f * pc[1] / pc[2] + cy
            lit = i == on_idx
            rad = f * (0.30 if lit else 0.15) / pc[2]
            if lit:
                rad = max(rad, 1.0)
            elif rad < 0.6:
                continue
            u0, u1 = int(max(0, math.floor(u - rad))), int(min(Ww, math.ceil(u + rad) + 1))
            v0, v1 = int(max(0, math.floor(v - rad))), int(min(Hh, math.ceil(v + rad) + 1))
            if u0 >= u1 or v0 >= v1:
                continue
            yy, xx = np.mgrid[v0:v1, u0:u1]
            ddx, ddy = xx + 0.5 - u, yy + 0.5 - v
            m = ddx ** 2 + ddy ** 2 <= rad ** 2 + 0.25
            if lit and h['kind'] == 'left' and i == 2 and rad >= 2.5:   # green arrow (points to driver's left): triangle-ish mask
                m &= np.abs(ddy) <= 0.35 * rad + 0.6 * (ddx + rad) * 0.5
            m &= pc[2] <= depth[v0:v1, u0:u1] + 0.3
            c = LAMP_ON[col] if lit else LAMP_OFF
            rgb[v0:v1, u0:u1][m] = c


def ego_pose(w):
    return (w.ego['x'], w.ego['y'], w.ego['yaw'])


def render_world(w, lights=True):
    """6 cams for the current world state. Returns uint8 (6,H,W,3), ids (6,H,W)."""
    ego = ego_pose(w)
    boxes = dynamic_boxes(w, ego[:2])
    L = w.lights() if lights else None
    imgs, idb = [], []
    for cam in RIG:
        rgb, _, ids = render_cam(cam, ego, boxes, L)
        imgs.append((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)); idb.append(ids)
    return np.stack(imgs), np.stack(idb)


def project_ego_points(cam, P):
    """Project ego-frame points (N,3) -> pixel (N,2), camera-z (N,)."""
    pc = (P - cam['t']) @ cam['R'].T
    z = pc[:, 2]
    uv = pc[:, :2] / np.maximum(z, 1e-6)[:, None] * cam['K'][0, 0] + cam['K'][[0, 1], [2, 2]]
    return uv, z
