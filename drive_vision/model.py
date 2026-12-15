"""6-camera -> BEV perception net (Simple-BEV style, parameter-free lifting with the known camera rig).
Shared small CNN per camera (stride-8 features) -> for every BEV cell (1 m, +-60 m) and 4 heights, project into each
camera and bilinearly sample its feature map (grid_sample), average over the cameras that see the point -> BEV CNN at
2 m cells -> CenterNet heads (car/ped heatmap, sub-cell offset, log size, heading sin/cos).
Traffic light: front-camera feature map -> small conv + spatial pooling -> (main, left) 3-way classifiers."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import render as R

BEV_R = 60.0          # +-60 m square around the ego
LIFT_CELL = 1.0       # lifting resolution
OUT_CELL = 2.0        # head resolution
NL = int(2 * BEV_R / LIFT_CELL)   # 120
NO = int(2 * BEV_R / OUT_CELL)    # 60
POOL = NL // NO
HEIGHTS = (0.15, 0.6, 1.1, 1.6)
FEAT_C = 32


def cell_centers(n, cell):
    """Row i -> x = R - (i+.5)cell (forward at top); col j -> y = R - (j+.5)cell (left on the left)."""
    c = BEV_R - (np.arange(n) + 0.5) * cell
    return c  # same formula for x (rows) and y (cols)


def lift_grid():
    xs = cell_centers(NL, LIFT_CELL); ys = cell_centers(NL, LIFT_CELL)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    grids, masks = [], []
    for cam in R.RIG:
        g_z, m_z = [], []
        for z in HEIGHTS:
            P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
            uv, zc = R.project_ego_points(cam, P)
            un = uv[:, 0] / R.W_IMG * 2 - 1; vn = uv[:, 1] / R.H_IMG * 2 - 1
            m = (zc > 0.5) & (np.abs(un) <= 1) & (np.abs(vn) <= 1)
            un[~m] = -2; vn[~m] = -2
            g_z.append(np.stack([un, vn], 1).reshape(NL, NL, 2)); m_z.append(m.reshape(NL, NL))
        grids.append(np.concatenate(g_z, 0)); masks.append(np.stack(m_z))   # (Z*NL, NL, 2), (Z, NL, NL)
    return torch.tensor(np.stack(grids), dtype=torch.float32), torch.tensor(np.stack(masks), dtype=torch.float32)


FEAT_HW = (R.H_IMG // 8, R.W_IMG // 8)


def lift_matrix(grid, mask, hw, pool=1):
    """Sparse matrix equal to grid_sample(bilinear, zeros padding, align_corners=False) + masked mean over cameras."""
    h, w = hw
    NC = grid.shape[0]; Z = len(HEIGHTS)
    g = grid.view(NC, Z, NL, NL, 2).numpy(); m = mask.numpy()
    cnt = np.maximum(m.sum(0), 1)                       # (Z,NL,NL)
    rows, cols, vals = [], [], []
    tgt = np.arange(Z * NL * NL).reshape(Z, NL, NL)
    for k in range(NC):
        ok = m[k] > 0
        fx = ((g[k, ..., 0] + 1) * w - 1) / 2; fy = ((g[k, ..., 1] + 1) * h - 1) / 2
        x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int)
        for dx in (0, 1):
            for dy in (0, 1):
                xx, yy = x0 + dx, y0 + dy
                wt = (1 - np.abs(fx - xx)) * (1 - np.abs(fy - yy)) / cnt
                v = ok & (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h) & (wt > 0)
                rows.append(tgt[v]); cols.append(k * h * w + yy[v] * w + xx[v]); vals.append(wt[v])
    rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    if pool > 1:   # average pool x pool lift cells into one output cell (supersampled lift at NO x NO)
        z, rem = np.divmod(rows, NL * NL); i, j = np.divmod(rem, NL)
        n2 = NL // pool
        rows = z * n2 * n2 + (i // pool) * n2 + (j // pool); vals = vals / pool ** 2
    n2 = NL // pool
    S = torch.sparse_coo_tensor(torch.tensor(np.stack([rows, cols])), torch.tensor(vals, dtype=torch.float32),
                                (Z * n2 * n2, NC * h * w)).coalesce()
    return S


def cbr(i, o, s=1, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = cbr(c, c); self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class CamNet(nn.Module):
    def __init__(self, c=FEAT_C):
        super().__init__()
        self.s1 = nn.Sequential(cbr(3, 24, 2), cbr(24, 32, 2), cbr(32, 32))          # /4
        self.s2 = nn.Sequential(cbr(32, 64, 2), Res(64))                             # /8
        self.s3 = nn.Sequential(cbr(64, 96, 2), Res(96))                             # /16
        self.lat = nn.Conv2d(96, 64, 1)
        self.out = cbr(64, c)

    def forward(self, x):
        f8 = self.s2(self.s1(x)); f16 = self.s3(f8)
        f = f8 + F.interpolate(self.lat(f16), size=f8.shape[-2:], mode='bilinear', align_corners=False)
        return self.out(f)


class BEVNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cam = CamNet()
        g, m = lift_grid()
        self.register_buffer('grid', g); self.register_buffer('mask', m)
        self.lift_S = lift_matrix(g, m, FEAT_HW, pool=POOL)
        self.lift_S_full = None   # sparse (Z*NL*NL, 6*h*w), not a buffer (rebuilt at init)
        cin = FEAT_C * len(HEIGHTS) + 2
        self.reduce = cbr(cin, 64, 1, 1)
        self.b1 = nn.Sequential(Res(64), Res(64))                                      # 60x60 (2 m)
        self.b2 = nn.Sequential(cbr(64, 96, 2), Res(96), Res(96))                      # 30x30
        self.up = nn.Conv2d(96, 64, 1)
        self.fuse = nn.Sequential(Res(64), cbr(64, 64))
        def head(o, bias=0.0):
            h = nn.Sequential(cbr(64, 48), nn.Conv2d(48, o, 1))
            nn.init.constant_(h[-1].bias, bias); return h
        self.hm = head(2, -2.19); self.off = head(2); self.size = head(2); self.rot = head(2)
        self.light = nn.Sequential(cbr(FEAT_C, 32), nn.AdaptiveAvgPool2d((7, 12)), nn.Flatten(),
                                   nn.Linear(32 * 7 * 12, 128), nn.ReLU(inplace=True), nn.Linear(128, 6))
        yy = torch.tensor(cell_centers(NO, OUT_CELL) / BEV_R, dtype=torch.float32)
        self.register_buffer('coord', torch.stack(torch.meshgrid(yy, yy, indexing='ij'))[None])

    def lift(self, f):
        """Fast path: one sparse matmul with the precomputed bilinear+camera-mean weights (same result as lift_ref)."""
        B, NC, C, h, w = f.shape
        X = f.permute(1, 3, 4, 0, 2).reshape(NC * h * w, B * C)
        Y = torch.sparse.mm(self.lift_S, X)                      # (Z*NO*NO, B*C)
        Z = len(HEIGHTS)
        bev = Y.view(Z, NO, NO, B, C).permute(3, 4, 0, 1, 2).reshape(B, C * Z, NO, NO)
        return torch.cat([bev, self.coord.expand(B, -1, -1, -1)], 1)

    def lift_ref(self, f):
        """Reference (slow) lifting with grid_sample, used only to test lift(). f (B,6,C,h,w) -> (B, C*Z+2, NO, NO)."""
        B, NC, C = f.shape[:3]
        Z = len(HEIGHTS)
        acc = 0
        for k in range(NC):
            s = F.grid_sample(f[:, k], self.grid[k:k + 1].expand(B, -1, -1, -1), mode='bilinear', padding_mode='zeros', align_corners=False)
            acc = acc + s.view(B, C, Z, NL, NL) * self.mask[k][None, None]
        cnt = self.mask.sum(0).clamp(min=1)[None, None]
        bev = F.avg_pool2d((acc / cnt).view(B, C * Z, NL, NL), POOL)
        return torch.cat([bev, self.coord.expand(B, -1, -1, -1)], 1)

    def forward(self, imgs):
        """imgs uint8 (B,6,H,W,3) -> dict of BEV maps (B,*,60,60) and light logits (B,2,3)."""
        B = imgs.shape[0]
        x = imgs.permute(0, 1, 4, 2, 3).reshape(B * 6, 3, R.H_IMG, R.W_IMG).float() / 255.0
        x = (x - 0.6) / 0.25
        f = self.cam(x)
        f = f.view(B, 6, *f.shape[1:])
        bev = self.reduce(self.lift(f))
        a = self.b1(bev); b = self.b2(a)
        y = self.fuse(a + F.interpolate(self.up(b), size=a.shape[-2:], mode='bilinear', align_corners=False))
        return dict(hm=self.hm(y), off=self.off(y), size=self.size(y), rot=self.rot(y),
                    light=self.light(f[:, 0]).view(B, 2, 3))


# ---------------- targets / loss / decode ----------------
SIGMA = (1.0, 0.7)


def make_targets(objs):
    """objs (MAX_OBJ, 11) from gen_data -> numpy target maps at NO x NO."""
    hm = np.zeros((2, NO, NO), np.float32)
    reg = np.zeros((6, NO, NO), np.float32)   # off_i, off_j, log l, log w, sin, cos
    msk = np.zeros((NO, NO), np.float32)
    ii, jj = np.meshgrid(np.arange(NO), np.arange(NO), indexing='ij')
    for o in objs:
        if o[0] < 0 or o[7] < 1 or abs(o[1]) >= BEV_R or abs(o[2]) >= BEV_R:
            continue
        cls = int(o[0])
        ci = (BEV_R - o[1]) / OUT_CELL - 0.5; cj = (BEV_R - o[2]) / OUT_CELL - 0.5
        pi, pj = int(round(ci)), int(round(cj))
        pi, pj = min(max(pi, 0), NO - 1), min(max(pj, 0), NO - 1)
        g = np.exp(-((ii - ci) ** 2 + (jj - cj) ** 2) / (2 * SIGMA[cls] ** 2))
        hm[cls] = np.maximum(hm[cls], g); hm[cls, pi, pj] = 1.0
        reg[:, pi, pj] = [ci - pi, cj - pj, math.log(o[4]), math.log(o[5]), math.sin(o[3]), math.cos(o[3])]
        msk[pi, pj] = 1
    return hm, reg, msk


def focal(pred, gt):
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float(); neg = 1 - pos
    pl = torch.log(p) * (1 - p) ** 2 * pos
    nl = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    npos = pos.sum().clamp(min=1)
    return -(pl.sum() + nl.sum()) / npos


def loss_fn(out, hm, reg, msk, light, lvalid):
    lh = focal(out['hm'], hm)
    m = msk[:, None]; n = msk.sum().clamp(min=1)
    lo = (F.l1_loss(out['off'], reg[:, 0:2], reduction='none') * m).sum() / n
    ls = (F.l1_loss(out['size'], reg[:, 2:4], reduction='none') * m).sum() / n
    lr = (F.l1_loss(out['rot'], reg[:, 4:6], reduction='none') * m).sum() / n
    ce = F.cross_entropy(out['light'].reshape(-1, 3), light.reshape(-1), reduction='none').view(-1, 2).sum(1)
    ll = (ce * lvalid).sum() / lvalid.sum().clamp(min=1)
    tot = lh + lo + 0.5 * ls + lr + 0.5 * ll
    return tot, dict(hm=lh.item(), off=lo.item(), size=ls.item(), rot=lr.item(), light=ll.item())


@torch.no_grad()
def decode(out, thr=0.3, k=60):
    """-> per batch item list of (cls, x, y, yaw, l, w, score)."""
    hm = torch.sigmoid(out['hm'])
    keep = (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    hm = hm * keep
    B = hm.shape[0]
    res = []
    for b in range(B):
        sc, idx = hm[b].reshape(-1).topk(k)
        dets = []
        for s, ix in zip(sc.tolist(), idx.tolist()):
            if s < thr:
                break
            c, rem = divmod(ix, NO * NO); i, j = divmod(rem, NO)
            oi, oj = out['off'][b, :, i, j].tolist()
            x = BEV_R - (i + oi + 0.5) * OUT_CELL; y = BEV_R - (j + oj + 0.5) * OUT_CELL
            l, w = torch.exp(out['size'][b, :, i, j]).tolist()
            sn, cs = out['rot'][b, :, i, j].tolist()
            dets.append((c, x, y, math.atan2(sn, cs), l, w, s))
        res.append(dets)
    return res
