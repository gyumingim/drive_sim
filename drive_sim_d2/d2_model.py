"""d2 M1: multi-modal student (Hydra-MDP / DiffusionDrive / MTR-style anchors + scores).
Same encoder as model.Student (scen interface). Head: K anchor trajectories (fixed, k-means of expert plans + an explicit 'stop' anchor = all
zeros) + per-mode offset regression + per-mode score (logit).
Training (d2_train.py): winner = anchor closest to the expert plan (mean |.| over 8x2, same metric as the L1 imitation loss);
loss = L1(mode_winner, expert) + CLS_W * CE(scores, winner) (+ the unchanged 8-class intent aux CE).
Inference: forward() returns the TOP-SCORED mode (8x2), so every existing eval / sim path drives it unchanged; modes() returns all.
Checkpoints carry cfg['mm'] = K; load_any() builds the right class (old checkpoints -> model.Student)."""
import json, time
import numpy as np
import torch
import torch.nn as nn
import model as mdl

OFF_SCALE = 5.0


class StudentMM(mdl.Student):
    def __init__(self, mm=16, **cfg):
        super().__init__(**cfg)
        d = cfg.get('d', 64); self.mm = mm
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, mm * 16))
        self.score_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, mm))
        self.register_buffer('anchors', torch.zeros(mm, 8, 2))

    def encode(self, toks, pad):
        xs, ms = [], []
        for k in self.keys:
            xs.append(self.emb[k](toks[k]) + self.type_emb[k]); ms.append(pad[k])
        return self.enc(torch.cat(xs, 1), src_key_padding_mask=torch.cat(ms, 1))[:, 0]

    def modes(self, toks, pad, with_aux=False):
        h = self.encode(toks, pad)
        traj = self.anchors.unsqueeze(0) + self.head(h).view(-1, self.mm, 8, 2) * OFF_SCALE
        logit = self.score_head(h)
        if with_aux:
            return traj, logit, (self.aux_head(h) if self.aux else None)
        return traj, logit

    def forward(self, toks, pad, with_aux=False):
        out = self.modes(toks, pad, with_aux)
        traj, logit = out[0], out[1]
        plan = traj[torch.arange(traj.shape[0], device=traj.device), logit.argmax(1)]
        if with_aux:
            return plan, out[2]
        return plan


def assign(y, anchors):
    """expert plans y (B,8,2), anchors (K,8,2) -> winner index (B,) by mean abs distance."""
    return (y[:, None] - anchors[None]).abs().mean(dim=(2, 3)).argmin(1)


def mm_loss(traj, logit, y, wt, cls_w, anchors):
    """WTA L1 on the winner (anchor closest to the expert) + CE on the winner; returns (loss, winner, parts)."""
    with torch.no_grad():
        win = assign(y, anchors)
    ar = torch.arange(y.shape[0], device=y.device)
    reg = (traj[ar, win] - y).abs().mean(dim=(1, 2))
    ce = nn.functional.cross_entropy(logit, win, reduction='none')
    L = (reg * wt).sum() / wt.sum() + cls_w * (ce * wt).sum() / wt.sum()
    return L, win, dict(reg=reg, ce=ce)


def kmeans_anchors(wps, K, seed=0, iters=40):
    """wps (N,8,2) float -> (K,8,2): anchor 0 = stop (all zeros, fixed), K-1 free centers by k-means++ / Lloyd (euclidean, 16-D)."""
    rng = np.random.default_rng(seed); X = wps.reshape(len(wps), -1).astype(np.float64)
    C = [np.zeros(16)]
    for _ in range(K - 1):   # k-means++ seeding (distance to the nearest existing center, incl. the fixed stop anchor)
        d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for k in range(1, K):
            if (lab == k).any():
                C[k] = X[lab == k].mean(0)
        C[0] = 0.0
    lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    return C.reshape(K, 8, 2).astype(np.float32), np.bincount(lab, minlength=K)


def load_any(path):
    c = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(c['cfg'])
    if cfg.get('mm'):
        net = StudentMM(**cfg)
    else:
        cfg.pop('mm', None); net = mdl.Student(**cfg)
    net.load_state_dict(c['state']); net.eval()
    net.max_obj = c.get('max_obj', 24) if cfg.get('scen') else None
    return net


def patch_loaders():
    """every eval path that calls model.load_student gets load_any (MM checkpoints drive their top-scored mode)."""
    mdl.load_student = load_any
    try:
        import student_s
        if hasattr(student_s, 'load_student'):
            student_s.load_student = load_any
    except ImportError:
        pass
