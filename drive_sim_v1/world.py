"""v1 PHASE 2 world model: map raster (0.1 m, painter order copied from the three.js viewer), 3D boxes, 6-camera ray-cast renderer
(numpy, CPU, exact pinhole = rig6.json), GT BEV (ego frame).
Frames: world (sim) x, y, z up; ego x forward, y left, z up (origin = car centre on the ground);
camera OpenCV X right, Y down, Z forward. p_cam = R @ p_ego + t."""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw

RES = 0.1                       # raster m / px
# render classes of the ground raster
OFF, WALK, ROAD, WLINE, YLINE, MARK, GRASS, APRON = range(8)
DRIVABLE = (ROAD, WLINE, YLINE, MARK, APRON)
# ---------------- camera rig ----------------
IMW, IMH, SS = 160, 96, 2       # image size, supersampling factor
HFOV, PITCH = 70.0, -8.0
RIG6 = [dict(name='front', x=1.2, y=0.0, z=1.45, yaw=0), dict(name='front_left', x=0.8, y=0.9, z=1.40, yaw=60),
        dict(name='front_right', x=0.8, y=-0.9, z=1.40, yaw=-60), dict(name='rear', x=-2.2, y=0.0, z=1.30, yaw=180),
        dict(name='rear_left', x=-1.0, y=0.9, z=1.40, yaw=120), dict(name='rear_right', x=-1.0, y=-0.9, z=1.40, yaw=-120)]


def cam_R(yaw_deg, pitch_deg=PITCH):
    a, p = math.radians(yaw_deg), math.radians(pitch_deg)
    Z = np.array([math.cos(p) * math.cos(a), math.cos(p) * math.sin(a), math.sin(p)])
    X = np.array([math.sin(a), -math.cos(a), 0.0])
    Y = np.cross(Z, X)
    return np.stack([X, Y, Z])          # rows = camera axes in ego coords -> R_cam_from_ego


def rig6(W=IMW, H=IMH):
    fx = W / 2 / math.tan(math.radians(HFOV / 2))
    out = []
    for c in RIG6:
        R = cam_R(c['yaw']); C = np.array([c['x'], c['y'], c['z']])
        out.append(dict(c, hfov=HFOV, pitch=PITCH, W=W, H=H, K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]],
                        R_cam_from_ego=R.tolist(), t_cam_from_ego=(-R @ C).tolist()))
    return out


def write_rig(path):
    meta = dict(ego_frame='x forward, y left, z up; origin = car centre on the ground (sim pose x, y, yaw)',
                camera_frame='OpenCV: X right, Y down, Z forward; pinhole, no distortion; pitch %.0f deg (down), roll 0' % PITCH,
                projection='p_cam = R @ p_ego + t; u = fx*X/Z + cx, v = fy*Y/Z + cy (pixel centres at +0.5)',
                world_to_three='sim (x, y, h) -> three (x, h, -y); three camera = lookAt along Z with up (0,1,0) => same R',
                cams=rig6())
    json.dump(meta, open(path, 'w', encoding='utf-8'), indent=1)


# ---------------- map raster ----------------
class Raster:
    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y1 = x0, y1
        self.w, self.h = int(math.ceil((x1 - x0) / RES)), int(math.ceil((y1 - y0) / RES))
        self.img = Image.new('L', (self.w, self.h), OFF); self.d = ImageDraw.Draw(self.img)

    def px(self, x, y):
        return ((x - self.x0) / RES, (self.y1 - y) / RES)

    def poly(self, pts, v):
        if len(pts) >= 3:
            self.d.polygon([self.px(*p) for p in pts], fill=v)

    def disc(self, cx, cy, r, v):
        a, b = self.px(cx - r, cy + r), self.px(cx + r, cy - r); self.d.ellipse([a, b], fill=v)

    def quads(self, L, R, v):           # L, R: (n, 2) left / right edge points of a strip
        for k in range(len(L) - 1):
            self.poly([L[k], L[k + 1], R[k + 1], R[k]], v)

    def array(self):
        return np.asarray(self.img)

    def lookup(self, A, x, y):          # nearest cell, OFF outside
        i = ((self.y1 - y) / RES).astype(np.int64); j = ((x - self.x0) / RES).astype(np.int64)
        ok = (i >= 0) & (i < self.h) & (j >= 0) & (j < self.w)
        out = np.full(x.shape, OFF, np.uint8); out[ok] = A[i[ok], j[ok]]; return out


def _strip_s(r, pts, hd, o0, o1, v, i0=0, i1=None):      # scenario strip: + offset = left of polyline direction
    pts = np.asarray(pts, float); hd = np.asarray(hd, float)
    i1 = len(pts) - 1 if i1 is None else i1
    if i1 - i0 < 1:
        return
    P = pts[i0:i1 + 1]; n = np.stack([-np.sin(hd[i0:i1 + 1]), np.cos(hd[i0:i1 + 1])], 1)
    r.quads(P + o0 * n, P + o1 * n, v)


def _strip_g(r, a, d0, d1, o0, o1, v):                    # generic-map strip: + offset = right of inbound travel
    d = np.asarray(a['d'], float); cl = np.asarray(a['cl'], float); t = np.asarray(a['t'], float)
    n = max(2, int(math.ceil(abs(d1 - d0) / 1.0)) + 1); s = np.linspace(d0, d1, n)
    c = np.stack([np.interp(s, d, cl[:, 0]), np.interp(s, d, cl[:, 1])], 1)
    tt = np.stack([np.interp(s, d, t[:, 0]), np.interp(s, d, t[:, 1])], 1)
    # extrapolate linearly below d[0] (JS clamps the segment index and extrapolates)
    lo = s < d[0]
    if lo.any():
        c[lo] = cl[0] + (s[lo] - d[0])[:, None] * (cl[1] - cl[0]) / (d[1] - d[0])
    nr = np.stack([-tt[:, 1], tt[:, 0]], 1)
    r.quads(c + o0 * nr, c + o1 * nr, v)


def map_points(st, gm):
    P = []
    if st:
        m = st['draw']
        if m.get('cl'): P += m['cl']
        for L in m.get('legs', []):
            if 'cl' in L: P += L['cl']
            elif 'phi' in L:
                e = m['de'] + m['legl']; P += [[e * math.cos(L['phi']), e * math.sin(L['phi'])]]
        if m['kind'] == 'rot': P += [[m['Ro'], m['Ro']], [-m['Ro'], -m['Ro']]]
        P += [o['p'] for o in st['statics']]
    else:
        for a in gm['apps']: P += a['cl']
        for J in gm['junctions']: P += J['poly']
    return np.asarray(P, float)


def build_raster(st, gm, extra_pts, pad=45.0):
    P = map_points(st, gm)
    if len(extra_pts): P = np.concatenate([P, extra_pts])
    x0, y0 = P.min(0) - pad; x1, y1 = P.max(0) + pad
    r = Raster(x0, y0, x1, y1)
    if st:
        m = st['draw']; k = m['kind']
        if k == 'road':
            pts, hd, lw, sh = m['cl'], m['hd'], m['lw'], m.get('shoulder', 0) or 0
            _strip_s(r, pts, hd, -lw - sh - 2.5, lw + sh + 2.5, WALK); _strip_s(r, pts, hd, -lw - sh, lw + sh, ROAD)
            for o, v in ((0.13, YLINE), (-0.13, YLINE), (lw - 0.1, WLINE), (-lw + 0.1, WLINE)):
                _strip_s(r, pts, hd, o - 0.06, o + 0.06, v)
        elif k == 'junction':
            lw, sh, sw, H = m['lw'], m.get('shoulder', 0) or 0, m['sw'], m['H']
            r.disc(0, 0, H + sw + 0.8, WALK)
            for L in m['legs']: _strip_s(r, L['cl'], L['hd'], -lw - sh - sw, lw + sh + sw, WALK)
            r.disc(0, 0, H + 0.8, ROAD)
            for L in m['legs']: _strip_s(r, L['cl'], L['hd'], -lw - sh, lw + sh, ROAD)
            for L in m['legs']:
                pts, hd = L['cl'], L['hd']; n = len(pts) - 1
                for o in (0.13, -0.13): _strip_s(r, pts, hd, o - 0.06, o + 0.06, YLINE, 4, n)
                for o in (lw - 0.1, -lw + 0.1): _strip_s(r, pts, hd, o - 0.06, o + 0.06, WLINE, 1, n)
                if m.get('ctrl') == 'allstop' or L.get('minor'):
                    q, h = np.array(pts[4]), hd[4]; u = np.array([math.cos(h), math.sin(h)]); nn = np.array([-math.sin(h), math.cos(h)])
                    c = q + nn * lw / 2
                    r.poly([c - u * 0.225 - nn * lw / 2, c + u * 0.225 - nn * lw / 2, c + u * 0.225 + nn * lw / 2, c - u * 0.225 + nn * lw / 2], MARK)
                o = -lw + 0.5
                while o <= lw - 0.4 + 1e-9:
                    _strip_s(r, pts, hd, o - 0.27, o + 0.27, MARK, 0, min(n, 3)); o += 1.1
        elif k == 'rot':
            lw, med = m['lw'], m['med']
            legs = []
            for L in m['legs']:
                ds = np.arange(m['R2'], m['de'] + m['legl'] + 1e-6, 1.0)
                pts = np.stack([ds * math.cos(L['phi']), ds * math.sin(L['phi'])], 1); hd = np.full(len(ds), L['phi'])
                legs.append((pts, hd, max(0, int(round(m['de'] - m['R2'])))))
            for pts, hd, iDe in legs: _strip_s(r, pts, hd, -(med + lw) - 2.5, med + 2 * lw + 2.5, WALK)
            r.disc(0, 0, m['Ro'] + 0.3, ROAD)
            for pts, hd, iDe in legs: _strip_s(r, pts, hd, -(med + lw), med + 2 * lw, ROAD)
            r.disc(0, 0, m['Ri'] + m['apron'], APRON); r.disc(0, 0, m['Ri'], GRASS)
            for pts, hd, iDe in legs:
                _strip_s(r, pts, hd, -med, med, WALK, iDe)
                for o in (med + 2 * lw - 0.25, -(med + lw) + 0.25): _strip_s(r, pts, hd, o - 0.06, o + 0.06, WLINE, iDe)
                n = len(pts) - 1
                for kk in range(iDe + 4, n, 8): _strip_s(r, pts, hd, med + lw - 0.065, med + lw + 0.065, WLINE, kk, min(n, kk + 3))
                o = med + 0.3; phi = hd[0]; u = np.array([math.cos(phi), math.sin(phi)])
                while o < med + 2 * lw - 0.2:
                    p0, p1 = pts[iDe] - 0.25 * u, pts[iDe] + 0.25 * u
                    _strip_s(r, [p0, p1], [phi, phi], o - 0.275, o + 0.275, MARK); o += 1.1
            rr = m['R1'] + m['lw'] / 2; a = 0.0
            while a < 2 * math.pi:
                a1 = a + 2.5 / rr; aa = np.linspace(a, a1, 4)
                _strip_s(r, np.stack([rr * np.cos(aa), rr * np.sin(aa)], 1), aa + math.pi / 2, -0.065, 0.065, WLINE)
                a += 6 / rr
        elif k == 'alley':
            _strip_s(r, m['cl'], m['hd'], -m['width'] / 2, m['width'] / 2, ROAD)
    else:
        for J in gm['junctions']: r.disc(J['c'][0], J['c'][1], J['H'] + 4.5, WALK)
        for a in gm['apps']: _strip_g(r, a, a['H'], a['d'][-1], -a['half'] - 3.0, a['half'] + 3.0, WALK)
        for J in gm['junctions']: r.poly(J['poly'], ROAD)
        for a in gm['apps']: _strip_g(r, a, a['H'] - 0.5, a['d'][-1], -a['half'], a['half'], ROAD)
        for a in gm['apps']:
            far, H, RH, lo = a['d'][-1], a['H'], a['half'], a['lo']; P_ = H + a['pocket']; T = P_ + a['taper']
            ln = lambda d0, d1, o, v, w=0.12: _strip_g(r, a, d0, d1, o - w / 2, o + w / 2, v)
            ln(H + 0.5, far, -lo / 2 + 0.13, YLINE); ln(H + 0.5, far, -lo / 2 - 0.13, YLINE)
            if T < far: ln(T, far, lo / 2, YLINE)
            ln(H + 0.5, far, RH - 0.25, WLINE); ln(H + 0.5, far, -RH + 0.25, WLINE)
            ln(a['stop_d'], min(a['stop_d'] + 18, P_), lo / 2, WLINE, 0.13)
            d = a['stop_d'] + 18
            while d < P_:
                ln(d, min(d + 4, P_), lo / 2, WLINE, 0.13); d += 9
            if P_ < far: _strip_g(r, a, P_, min(T, far), lo / 2 - 0.06, lo / 2 + 0.06, YLINE)
            _strip_g(r, a, a['stop_d'] - 0.22, a['stop_d'] + 0.22, -lo / 2, RH - 0.1, MARK)
            o = -RH + 0.5
            while o <= RH - 0.4 + 1e-9:
                _strip_g(r, a, a['cw_c'] - 1.5, a['cw_c'] + 1.5, o - 0.27, o + 0.27, MARK); o += 1.1
    return r


# ---------------- 3D boxes ----------------
# box = (cx, cy, yaw, L, W, H, z0, kind, colour_rgb); kinds: car, ped, bld, wall, cone, barrier, pole
def _h(i, j, s):
    h = (i * 374761393 + j * 668265263 + s * 2147483647) & 0xffffffff
    h = (h ^ (h >> 13)) * 1274126177 & 0xffffffff; h ^= h >> 16
    return h / 4294967296.0


def buildings(r, A, alley=False):
    """Procedural buildings (decor, not in the sim): grid 12 m, kept >= margin away from every non-offroad raster cell."""
    forb = (A != OFF).astype(np.int32); I = np.pad(forb.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    def any_in(x0, y0, x1, y1):
        j0, j1 = int((x0 - r.x0) / RES), int((x1 - r.x0) / RES); i0, i1 = int((r.y1 - y1) / RES), int((r.y1 - y0) / RES)
        j0, i0 = max(j0, 0), max(i0, 0); j1, i1 = min(j1, r.w), min(i1, r.h)
        if j1 <= j0 or i1 <= i0: return False
        return I[i1, j1] - I[i0, j1] - I[i1, j0] + I[i0, j0] > 0
    M = 1.0 if alley else 4.0; out = []
    xs = np.arange(math.floor(r.x0 / 12), math.ceil((r.x0 + r.w * RES) / 12)); ys = np.arange(math.floor((r.y1 - r.h * RES) / 12), math.ceil(r.y1 / 12))
    for gx in xs:
        for gy in ys:
            gx, gy = int(gx), int(gy)
            if _h(gx, gy, 7) < 0.15: continue
            w, d, h = 6 + 5 * _h(gx, gy, 1), 6 + 5 * _h(gx, gy, 2), 4 + 22 * _h(gx, gy, 3) ** 2
            x, y = gx * 12 + (_h(gx, gy, 4) - 0.5) * 3, gy * 12 + (_h(gx, gy, 5) - 0.5) * 3
            hd = math.hypot(w, d) / 2
            if any_in(x - hd - M, y - hd - M, x + hd + M, y + hd + M): continue
            g = 70 + int(60 * _h(gx, gy, 6))
            out.append((x, y, 0.0, w, d, h, 0.0, 'bld', (g + 10, g, g - 10)))
    return out


CAR_COL = [(200, 200, 205), (40, 40, 45), (150, 30, 30), (30, 60, 140), (120, 125, 130), (230, 230, 230), (90, 100, 80), (180, 150, 60)]
PED_COL = [(200, 80, 60), (60, 90, 200), (220, 200, 60), (60, 160, 80), (180, 180, 180)]


def static_boxes(st):
    out = []
    if not st: return out
    for o in st['statics']:
        x, y = o['p']; yaw = o['yaw']; k = o['kind']
        if k == 'wall': out.append((x, y, yaw, o['L'], o['W'], o.get('h', 2.0) or 2.0, 0.0, 'wall', (150, 150, 155)))
        elif k == 'car': out.append((x, y, yaw, o['L'], o['W'], 1.5, 0.0, 'scar', (190, 170, 90) if o.get('hazard') else (120, 125, 135)))
        elif k == 'cone': out.append((x, y, yaw, 0.4, 0.4, 0.75, 0.0, 'cone', (240, 130, 30)))
        elif k == 'barrier': out.append((x, y, yaw, max(o['L'], 0.4), o['W'], 0.9, 0.0, 'barrier', (220, 60, 60)))
        elif k in ('stop', 'yield', 'limit'):
            out.append((x, y, yaw, 0.1, 0.1, 2.1, 0.0, 'pole', (140, 140, 140)))
            out.append((x, y, yaw, 0.08, 0.8, 0.8, 1.95, 'sign', (210, 40, 40) if k == 'stop' else (235, 235, 235)))
    return out


def agent_boxes(f):
    out = []
    for c in f['c']:
        out.append((c[1], c[2], c[3], 4.5, 1.9, 1.5, 0.0, 'car', CAR_COL[c[0] % len(CAR_COL)]))
    for i, p in enumerate(f['p']):
        out.append((p[0], p[1], p[2], 0.5, 0.5, 1.7, 0.0, 'ped', PED_COL[i % len(PED_COL)]))
    return out


# ---------------- renderer ----------------
GROUND_COL = np.array([[38, 42, 38], [105, 105, 110], [62, 64, 68], [225, 225, 225], [215, 180, 40], [235, 235, 235], [50, 85, 50], [92, 92, 98]], np.float32)


class Renderer:
    """Ray caster. Ground (map raster) is super-sampled ss x ss; boxes are traced at pixel centres (4x cheaper)."""
    def __init__(self, W=IMW, H=IMH, ss=SS):
        self.W, self.H, self.ss = W, H, ss
        self.cams = rig6(W, H)
        fx = self.cams[0]['K'][0][0]; self.tanh = W / 2 / fx
        def rays(k):
            u = (np.arange(W * k) + 0.5) / k; v = (np.arange(H * k) + 0.5) / k
            U, Vv = np.meshgrid(u, v)
            return np.stack([(U - W / 2) / fx, (Vv - H / 2) / fx, np.ones_like(U)], -1).reshape(-1, 3)
        self.dh, self.dl = rays(ss), rays(1)

    def render(self, r, A, ego, boxes, far=75.0, want_ids=False):
        ex, ey, eyaw = ego
        ce, se = math.cos(eyaw), math.sin(eyaw)
        Rwe = np.array([[ce, -se, 0], [se, ce, 0], [0, 0, 1]])
        bx = np.array([b[:7] for b in boxes], np.float64) if boxes else np.zeros((0, 7))
        bcol = np.array([b[8] for b in boxes], np.float32) if boxes else np.zeros((0, 3), np.float32)
        SKY0, SKY1 = np.array([28, 32, 42], np.float32), np.array([70, 90, 130], np.float32)
        imgs, idm = [], []
        for c in self.cams:
            R = np.array(c['R_cam_from_ego']); C = np.array([c['x'], c['y'], c['z']])
            Rw = Rwe @ R.T                                   # world_from_cam rotation
            O = Rwe @ C + np.array([ex, ey, 0.0])
            # ---- ground + sky at ss x ss
            D = self.dh @ Rw.T; n = len(D)
            col = SKY0 * (1 - np.clip(D[:, 2], 0, 1)[:, None]) + SKY1 * np.clip(D[:, 2], 0, 1)[:, None]
            g = D[:, 2] < -1e-6; tg = np.full(n, np.inf); tg[g] = -O[2] / D[g, 2]
            hit = tg < far * 1.5
            X = O[0] + tg[hit] * D[hit, 0]; Y = O[1] + tg[hit] * D[hit, 1]
            col[hit] = GROUND_COL[r.lookup(A, X, Y)]
            fog = np.clip((tg - 25) / (far - 25), 0, 1)[:, None]; fog[~np.isfinite(tg)] = 0
            col = col * (1 - fog) + SKY0 * fog
            k = self.ss
            img = col.reshape(self.H, k, self.W, k, 3).mean((1, 3)).reshape(-1, 3)
            # ---- boxes at pixel centres
            D = self.dl @ Rw.T; n = len(D)
            t = np.full(n, np.inf); g = D[:, 2] < -1e-6; t[g] = -O[2] / D[g, 2]
            ids = np.full(n, -1, np.int64)
            if want_ids:
                gh = g & (t < far * 1.5); ids[gh] = -2 - r.lookup(A, O[0] + t[gh] * D[gh, 0], O[1] + t[gh] * D[gh, 1]).astype(np.int64)
            if len(bx):
                rel = np.stack([bx[:, 0] - O[0], bx[:, 1] - O[1], bx[:, 6] + bx[:, 5] / 2 - O[2]], 1) @ Rw   # box centres in camera frame
                rad = 0.5 * np.sqrt(bx[:, 3] ** 2 + bx[:, 4] ** 2 + bx[:, 5] ** 2)
                keep = (rel[:, 2] > -rad) & (np.abs(rel[:, 0]) < rel[:, 2] * self.tanh + rad * 1.5) & (np.hypot(rel[:, 0], rel[:, 2]) < far + rad)
                B, BC, KI = bx[keep], bcol[keep], np.where(keep)[0]
                for s0 in range(0, len(B), 64):
                    Bs, Cs = B[s0:s0 + 64], BC[s0:s0 + 64]
                    cy, sy = np.cos(Bs[:, 2])[:, None], np.sin(Bs[:, 2])[:, None]
                    ox, oy = O[0] - Bs[:, 0:1], O[1] - Bs[:, 1:2]
                    lox, loy, loz = cy * ox + sy * oy, -sy * ox + cy * oy, O[2] - Bs[:, 6:7]
                    ldx, ldy = cy * D[None, :, 0] + sy * D[None, :, 1], -sy * D[None, :, 0] + cy * D[None, :, 1]
                    ldz = np.broadcast_to(D[None, :, 2], ldx.shape)
                    tn = np.full(ldx.shape, -np.inf); tf = np.full(ldx.shape, np.inf); ax = np.zeros(ldx.shape, np.int8)
                    for a, (lo_, ld, lo, hi) in enumerate(((lox, ldx, -Bs[:, 3:4] / 2, Bs[:, 3:4] / 2), (loy, ldy, -Bs[:, 4:5] / 2, Bs[:, 4:5] / 2),
                                                           (loz, ldz, np.zeros_like(Bs[:, 5:6]), Bs[:, 5:6]))):
                        inv = 1.0 / np.where(np.abs(ld) < 1e-9, 1e-9, ld)
                        t1, t2 = (lo - lo_) * inv, (hi - lo_) * inv
                        tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
                        upd = tmin > tn; ax[upd] = a; tn = np.maximum(tn, tmin); tf = np.minimum(tf, tmax)
                    ok = (tn < tf) & (tn > 0.05)
                    tn = np.where(ok, tn, np.inf); kb = tn.argmin(0); tb = tn[kb, np.arange(n)]
                    win = tb < t
                    if win.any():
                        shade = np.array([0.80, 0.62, 1.0], np.float32)[ax[kb[win], np.where(win)[0]]]
                        bc = Cs[kb[win]] * shade[:, None]
                        fg = np.clip((tb[win] - 25) / (far - 25), 0, 1)[:, None]
                        img[win] = bc * (1 - fg) + SKY0 * fg; t[win] = tb[win]; ids[win] = KI[s0 + kb[win]]
            imgs.append(np.clip(img.reshape(self.H, self.W, 3), 0, 255).astype(np.uint8)); idm.append(ids.reshape(self.H, self.W))
        return (np.stack(imgs), np.stack(idm)) if want_ids else np.stack(imgs)


# ---------------- GT BEV ----------------
BEV_M, BEV_RES = 40.0, 0.5          # 40 x 40 m around the ego, 0.5 m cells -> 80 x 80
NB = int(BEV_M / BEV_RES); SUB = 5   # 5 x 5 sub-samples (0.1 m) per cell
CLASSES = ['drivable', 'lane', 'stop_cw', 'vehicle', 'ped']


def bev_grid(sub=SUB):
    """Ego-frame (x, y) of the sub-sample points: row 0 = front (x = +20), col 0 = left (y = +20)."""
    n = NB * sub; c = (np.arange(n) + 0.5) * (BEV_RES / sub)
    X = BEV_M / 2 - c[:, None] * np.ones((1, n)); Y = BEV_M / 2 - np.ones((n, 1)) * c[None, :]
    return X, Y


_GX, _GY = bev_grid()


def gt_bev(r, A, ego, boxes):
    ex, ey, eyaw = ego; ce, se = math.cos(eyaw), math.sin(eyaw)
    WX, WY = ex + ce * _GX - se * _GY, ey + se * _GX + ce * _GY
    g = r.lookup(A, WX.ravel(), WY.ravel()).reshape(_GX.shape)
    veh = np.zeros(_GX.shape, bool); ped = np.zeros(_GX.shape, bool)
    for b in boxes:
        if b[7] not in ('car', 'scar', 'ped'): continue
        if math.hypot(b[0] - ex, b[1] - ey) > 32: continue
        dx, dy = WX - b[0], WY - b[1]
        cb, sb = math.cos(b[2]), math.sin(b[2])
        lx, ly = cb * dx + sb * dy, -sb * dx + cb * dy
        m = (np.abs(lx) <= b[3] / 2) & (np.abs(ly) <= b[4] / 2)
        if b[7] == 'ped': ped |= (lx ** 2 + ly ** 2) <= 0.35 ** 2
        else: veh |= m
    pool = lambda M: M.reshape(NB, SUB, NB, SUB).mean((1, 3))
    drv = pool(np.isin(g, DRIVABLE)) > 0.5
    lane = pool(np.isin(g, (WLINE, YLINE))) > 0
    mark = pool(g == MARK) > 0
    return np.stack([drv, lane, mark, pool(veh) > 0.3, pool(ped) > 0]).astype(np.uint8)


BEV_COL = dict(bg=(18, 20, 26), drivable=(60, 64, 74), lane=(235, 235, 235), stop_cw=(240, 200, 60), vehicle=(47, 124, 246), ped=(255, 150, 50))


def bev_rgb(b, thr=0.5):
    """b: (5, NB, NB) probabilities or 0/1 -> RGB image (painter order)."""
    img = np.zeros((NB, NB, 3), np.uint8); img[:] = BEV_COL['bg']
    for k, name in enumerate(CLASSES):
        img[b[k] > thr] = BEV_COL[name]
    c = NB // 2; img[c - 4:c + 5, c - 2:c + 2] = (255, 255, 255)    # ego (4.5 x 1.9 m)
    return img
