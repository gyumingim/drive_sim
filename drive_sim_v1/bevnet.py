"""Tesla-style (simplified) camera -> BEV network.
Shared per-camera CNN (stride 8) -> lift to BEV with the KNOWN rig geometry -> fuse 6 views -> BEV encoder -> 5 sigmoid maps.
lift='lss' : LSS-lite. Each feature pixel predicts a depth distribution over D bins (2..33 m); features * depth prob are splatted
             along the camera ray into BEV cells (sum pooling). Learns where along the ray things are (handles height / objects).
lift='ipm' : baseline. Every BEV cell is assumed to be on flat ground (z = 0), projected into each camera, and the feature there is
             sampled (bilinear) and averaged over the cameras that see it. Same backbone and BEV head -> only the lifting differs."""
import json, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

IMH, IMW, STRIDE = 96, 160, 8
FH, FW = IMH // STRIDE, IMW // STRIDE
NB, BEV_M, BEV_RES = 80, 40.0, 0.5
DBINS = torch.arange(2.0, 34.0, 1.0)            # 32 depth bins (m, along the camera Z axis)


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Backbone(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 24, 2), cbr(24, 24), cbr(24, 40, 2), cbr(40, 40), cbr(40, c, 2), cbr(c, c), cbr(c, c))

    def forward(self, x):
        return self.net(x)


class BevHead(nn.Module):
    def __init__(self, c, ncls=5):
        super().__init__()
        self.e1 = nn.Sequential(cbr(c, 64), cbr(64, 64))
        self.e2 = nn.Sequential(cbr(64, 96, 2), cbr(96, 96))
        self.e3 = nn.Sequential(cbr(96, 128, 2), cbr(128, 128))
        self.u2 = cbr(128 + 96, 96); self.u1 = cbr(96 + 64, 64)
        self.out = nn.Conv2d(64, ncls, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(a); c = self.e3(b)
        b = self.u2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='bilinear', align_corners=False), b], 1))
        a = self.u1(torch.cat([F.interpolate(b, size=a.shape[-2:], mode='bilinear', align_corners=False), a], 1))
        return self.out(a)


def load_rig(path):
    cams = json.load(open(path, encoding='utf-8'))['cams']
    return [(np.array(c['K'], np.float64), np.array(c['R_cam_from_ego'], np.float64), np.array(c['t_cam_from_ego'], np.float64)) for c in cams]


def bev_index(x, y):
    """ego (x, y) -> BEV row/col (row 0 = front x=+20, col 0 = left y=+20)."""
    return np.floor((BEV_M / 2 - x) / BEV_RES).astype(np.int64), np.floor((BEV_M / 2 - y) / BEV_RES).astype(np.int64)


class BevNet(nn.Module):
    def __init__(self, rig_path, lift='lss', c=48):
        super().__init__()
        self.lift, self.c = lift, c
        self.bb = Backbone(64)
        rig = load_rig(rig_path); self.ncam = len(rig)
        if lift == 'lss':
            self.dhead = nn.Conv2d(64, len(DBINS) + c, 1)
            # frustum: (cam, d, h, w) -> flat BEV index (or -1)
            u = (np.arange(FW) + 0.5) * STRIDE; v = (np.arange(FH) + 0.5) * STRIDE
            U, V = np.meshgrid(u, v)
            idx = []
            for K, R, t in rig:
                ray = np.stack([(U - K[0, 2]) / K[0, 0], (V - K[1, 2]) / K[1, 1], np.ones_like(U)], -1)   # (FH, FW, 3)
                pc = DBINS.numpy()[:, None, None, None] * ray[None]                                     # (D, FH, FW, 3)
                pe = (pc - t) @ R                                                                        # R^T (p - t)
                r_, c_ = bev_index(pe[..., 0], pe[..., 1])
                ok = (r_ >= 0) & (r_ < NB) & (c_ >= 0) & (c_ < NB) & (pe[..., 2] > -1.0) & (pe[..., 2] < 4.0)
                idx.append(np.where(ok, r_ * NB + c_, -1))
            idx = torch.from_numpy(np.stack(idx)).reshape(-1)       # (ncam * D * FH * FW)
            self.register_buffer('fidx', idx, persistent=False)
        else:
            self.fproj = nn.Conv2d(64, c, 1)
            # BEV cell centres on the ground -> normalized feature-map coords per camera
            r_ = (np.arange(NB) + 0.5); X = BEV_M / 2 - r_[:, None] * BEV_RES * np.ones((1, NB)); Y = BEV_M / 2 - np.ones((NB, 1)) * r_[None] * BEV_RES
            P = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
            grids, masks = [], []
            for K, R, t in rig:
                pc = P @ R.T + t; Z = pc[:, 2]
                u = K[0, 0] * pc[:, 0] / np.maximum(Z, 1e-3) + K[0, 2]; v = K[1, 1] * pc[:, 1] / np.maximum(Z, 1e-3) + K[1, 2]
                ok = (Z > 0.3) & (u >= 0) & (u < IMW) & (v >= 0) & (v < IMH)
                grids.append(np.stack([u / IMW * 2 - 1, v / IMH * 2 - 1], -1).reshape(NB, NB, 2)); masks.append(ok.reshape(NB, NB))
            self.register_buffer('grid', torch.tensor(np.stack(grids), dtype=torch.float32), persistent=False)
            self.register_buffer('gmask', torch.tensor(np.stack(masks), dtype=torch.float32), persistent=False)
        self.head = BevHead(c)

    def forward(self, img):                    # img: (B, ncam, 3, H, W) float in [0, 1]
        B = img.shape[0]
        f = self.bb(img.flatten(0, 1))          # (B*ncam, 64, FH, FW)
        if self.lift == 'lss':
            o = self.dhead(f); D = len(DBINS)
            dp = o[:, :D].softmax(1); ctx = o[:, D:]
            vol = dp.unsqueeze(1) * ctx.unsqueeze(2)                                  # (B*ncam, c, D, FH, FW)
            vol = vol.view(B, self.ncam, self.c, D, FH, FW).permute(0, 1, 3, 4, 5, 2).reshape(B, -1, self.c)   # (B, ncam*D*FH*FW, c)
            ok = self.fidx >= 0
            bev = torch.zeros(B, NB * NB, self.c, device=img.device, dtype=vol.dtype)
            bev.index_add_(1, self.fidx[ok], vol[:, ok])
            bev = bev.view(B, NB, NB, self.c).permute(0, 3, 1, 2)
        else:
            f = self.fproj(f)
            s = F.grid_sample(f, self.grid.repeat(B, 1, 1, 1), mode='bilinear', align_corners=False)   # (B*ncam, c, NB, NB)
            s = s.view(B, self.ncam, self.c, NB, NB) * self.gmask[None, :, None]
            bev = s.sum(1) / self.gmask.sum(0).clamp(min=1)[None, None]
        return self.head(bev)
