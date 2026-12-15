"""Train the student on procedural-map data (gen_g.py format). Same model/tokens as r3 (model.Student), so the result
runs on the original map (model.plan_for) and on any generic map (maps.plan_g).
python train_g.py --data data/r4_d0.npz[,more] --out data/student_r4_iter0.pt --init data/student_r3.pt --minutes 14"""
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
import model as mdl
from model import Student

SAMPLE = ['ego', 'cars', 'car_m', 'peds', 'ped_m', 'lights', 'route', 'cmd', 'own', 'stopd', 'lane_idx', 'map']
TABS = ['lane_pts', 'lane_type', 'route_mask', 'sig_pos', 'sig_head', 'sig_left', 'sig_valid', 'lane_valid']


def load(files):
    parts = [np.load(f) for f in files.split(',')]
    d, off = {}, 0
    for p in parts:
        n_maps = p['tab_lane_pts'].shape[0]
        for k in SAMPLE + ['wps', 'episode']:
            v = p[k] + off if k == 'map' else p[k]
            d.setdefault(k, []).append(v)
        for k in TABS:
            d.setdefault('tab_' + k, []).append(p['tab_' + k])
        off += n_maps
    return {k: np.concatenate(v) for k, v in d.items()}


def tokens(d, idx, noise=0.0, drop=0.0, speed_noise=0.0, speed_drop=0.0, sig_range=110.0):
    """Batched equivalent of maps.build_tokens_g (verified equal without augmentation)."""
    mi = d['map'][idx]; li = d['lane_idx'][idx].astype(np.int64); lv = li >= 0; li0 = np.where(lv, li, 0)
    lane_pts = torch.from_numpy(d['tab_lane_pts'][mi[:, None], li0])                         # (B,40,10,2)
    lane_type = F.one_hot(torch.from_numpy(d['tab_lane_type'][mi[:, None], li0].astype(np.int64)), 3).float()
    lane_route = torch.from_numpy(d['tab_route_mask'][mi[:, None], d['route'][idx].astype(np.int64)[:, None], li0].astype(np.float32))
    lane_ok = torch.from_numpy(lv & (d['tab_lane_valid'][mi[:, None], li0] > 0))
    ego = torch.from_numpy(d['ego'][idx]).float(); B = ego.shape[0]
    ex, ey, yaw, v = ego[:, 0], ego[:, 1], ego[:, 2], ego[:, 3]
    v_in = v
    if speed_noise > 0:
        v_in = (v + speed_noise * torch.randn_like(v)).clamp(min=0)
    if speed_drop > 0:
        v_in = torch.where(torch.rand_like(v) < speed_drop, torch.full_like(v, -1.0), v_in)
    c, s = torch.cos(yaw), torch.sin(yaw)
    E = lambda P: mdl.to_ego(P, ex.view(-1, *([1] * (P.dim() - 2))), ey.view(-1, *([1] * (P.dim() - 2))),
                             c.view(-1, *([1] * (P.dim() - 2))), s.view(-1, *([1] * (P.dim() - 2))))
    cmd = torch.from_numpy(d['cmd'][idx].astype(np.int64)); own = torch.from_numpy(d['own'][idx].astype(np.int64))
    stopd = torch.from_numpy(d['stopd'][idx]).float()
    ego_tok = torch.cat([(v_in / 10).unsqueeze(1), F.one_hot(cmd, 3).float(), (stopd / mdl.SC).clamp(-1, 2).unsqueeze(1), F.one_hot(own, 3).float()], 1)
    lp = E(lane_pts)
    dmin = lp.norm(dim=-1).min(-1).values.masked_fill(~lane_ok, 1e6)
    lane_tok = torch.cat([(lp / mdl.SC).flatten(2), lane_type, lane_route.unsqueeze(-1)], -1)
    near = dmin.topk(mdl.MAX_LANES, dim=1, largest=False).indices
    lane_tok = torch.gather(lane_tok, 1, near.unsqueeze(-1).expand(-1, -1, lane_tok.shape[-1]))
    lane_far = torch.gather(dmin, 1, near) > 60
    cars = torch.from_numpy(d['cars'][idx]).float(); cm = torch.from_numpy(d['car_m'][idx]).float()
    peds = torch.from_numpy(d['peds'][idx]).float(); pm = torch.from_numpy(d['ped_m'][idx]).float()
    if noise > 0:
        cars[..., :2] += noise * torch.randn_like(cars[..., :2]); peds[..., :2] += noise * torch.randn_like(peds[..., :2])
    if drop > 0:
        cm = cm * (torch.rand_like(cm) > drop).float(); pm = pm * (torch.rand_like(pm) > drop).float()
    cp = E(cars[..., :2]); dyaw = cars[..., 2] - yaw.unsqueeze(1)
    car_tok = torch.cat([cp / mdl.SC, torch.cos(dyaw).unsqueeze(-1), torch.sin(dyaw).unsqueeze(-1), cars[..., 3:4] / 10], -1)
    pp = E(peds[..., :2])
    pv = torch.stack([c.unsqueeze(1) * peds[..., 2] + s.unsqueeze(1) * peds[..., 3], -s.unsqueeze(1) * peds[..., 2] + c.unsqueeze(1) * peds[..., 3]], -1)
    ped_tok = torch.cat([pp / mdl.SC, pv / 2], -1)
    sp = E(torch.from_numpy(d['tab_sig_pos'][mi])); sh = torch.from_numpy(d['tab_sig_head'][mi]) - yaw.unsqueeze(1)
    scol = torch.from_numpy(d['lights'][idx].astype(np.int64)).reshape(B, -1)
    sig_tok = torch.cat([sp / mdl.SC, torch.cos(sh).unsqueeze(-1), torch.sin(sh).unsqueeze(-1), F.one_hot(scol, 3).float(),
                         torch.from_numpy(d['tab_sig_left'][mi]).unsqueeze(-1)], -1)
    sig_pad = (sp.norm(dim=-1) > sig_range) | torch.from_numpy(d['tab_sig_valid'][mi] == 0)
    toks = dict(ego=ego_tok.unsqueeze(1), lane=lane_tok, car=car_tok, ped=ped_tok, sig=sig_tok)
    pad = dict(ego=torch.zeros(B, 1, dtype=torch.bool), lane=lane_far, car=cm < 0.5, ped=pm < 0.5, sig=sig_pad)
    return toks, pad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--minutes', type=float, default=14)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=7e-4)
    ap.add_argument('--speed_noise', type=float, default=0.3)
    ap.add_argument('--speed_drop', type=float, default=0.1)
    ap.add_argument('--upweight', type=float, default=5.0)
    ap.add_argument('--max_steps', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(8); torch.manual_seed(0); np.random.seed(0)
    t0 = time.time()
    d = load(a.data)
    val = (d['episode'] % 20) == 0
    tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
    va_idx = va_idx[np.random.permutation(len(va_idx))[:20000]]
    print(f'samples train {len(tr_idx)} val {len(va_idx)} maps {len(d["tab_lane_pts"])} prep {time.time() - t0:.0f}s', flush=True)
    cfg = dict(d=64, layers=3, route_feat=False, view=90.0, max_cars=24, ped_r=60.0, perceived=True)
    net = Student(**cfg)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location='cpu')['state'])
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(d['wps']), 1, 2), np.float32), d['wps']], 1), axis=1), axis=-1).sum(-1)
    sm = (d['ego'][:, 3] < 0.5) & (plen > 3.0)
    d['w'] = np.where(sm, a.upweight, 1.0).astype(np.float32)
    print(f'start-moving samples: {int(sm.sum())} of {len(plen)} (weight {a.upweight})', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_ep = len(tr_idx) // a.bs; total = steps_per_ep * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    log = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), n_train=int(len(tr_idx)), n_val=int(len(va_idx)), epochs=[])
    log_path = a.out.replace('.pt', '_log.json')
    t_train = time.time(); stop = False; gstep = 0
    for e in range(a.epochs):
        net.train(); perm = np.random.permutation(tr_idx); tl = []
        for k in range(steps_per_ep):
            if gstep >= total:
                stop = True; break
            ii = np.sort(perm[k * a.bs:(k + 1) * a.bs])
            toks, pad = tokens(d, ii, noise=0.2, drop=0.05, speed_noise=a.speed_noise, speed_drop=a.speed_drop)
            y = torch.from_numpy(d['wps'][ii]); wt = torch.from_numpy(d['w'][ii])
            loss = ((net(toks, pad) - y).abs().mean(dim=(1, 2)) * wt).sum() / wt.sum()
            gstep += 1
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tl.append(loss.item())
            if (time.time() - t_train) / 60 > a.minutes:
                stop = True; break
        net.eval(); vl, ade, fde = [], [], []
        with torch.no_grad():
            for k in range(0, len(va_idx), 2048):
                ii = va_idx[k:k + 2048]; toks, pad = tokens(d, ii); y = torch.from_numpy(d['wps'][ii])
                p = net(toks, pad); err = (p - y).norm(dim=-1)
                vl.append((p - y).abs().mean().item()); ade.append(err.mean().item()); fde.append(err[:, -1].mean().item())
        row = dict(epoch=e + 1, train_l1=float(np.mean(tl)), val_l1=float(np.mean(vl)), val_ade=float(np.mean(ade)),
                   val_fde=float(np.mean(fde)), minutes=round((time.time() - t_train) / 60, 2), steps=len(tl))
        log['epochs'].append(row); print(json.dumps(row), flush=True)
        torch.save(dict(state=net.state_dict(), cfg=cfg, args=vars(a), epoch=e + 1), a.out)
        json.dump(log, open(log_path, 'w'), indent=1)
        if stop:
            print('time budget reached', flush=True); break
    log['train_minutes'] = round((time.time() - t_train) / 60, 2)
    json.dump(log, open(log_path, 'w'), indent=1)
    print('done', log['train_minutes'], 'min')
