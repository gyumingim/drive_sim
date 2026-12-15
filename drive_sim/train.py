"""Train the student on expert data. Usage:
python train.py --data data/train.npz --out data/student_r1.pt --epochs 10 --minutes 14 [--aug 1]"""
import argparse, json, time, math
import numpy as np
import torch
import sim
from model import Student, build_tokens

KEYS = ['ego', 'route', 'cars', 'car_m', 'peds', 'ped_m', 'lights', 'stopd']


def add_stopd(d):
    """Signed distance ego front -> own stop line, via projection onto the route polyline."""
    out = np.zeros(len(d['wps']), np.float32)
    for rid in range(12):
        idx = np.where(d['route'] == rid)[0]
        if len(idx) == 0:
            continue
        r = sim.ROUTES[rid]; P = r.pts.astype(np.float32)
        for k in range(0, len(idx), 4000):
            j = idx[k:k + 4000]
            xy = d['ego'][j, :2]
            i = np.argmin(((xy[:, None, :] - P[None]) ** 2).sum(-1), axis=1)
            out[j] = r.s_stop - (i * sim.RES + sim.CAR_L / 2)
    return out


def batch(d, idx):
    b = {k: torch.from_numpy(d[k][idx]) for k in KEYS}
    for k in ('ego', 'cars', 'car_m', 'peds', 'ped_m', 'stopd'):
        b[k] = b[k].float()
    return b, torch.from_numpy(d['wps'][idx]).float()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/train.npz')
    ap.add_argument('--out', default='data/student_r1.pt')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--minutes', type=float, default=14)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--aug', type=int, default=1, help='input noise: 0.2 m jitter + 5%% agent drop')
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--route_feat', type=int, default=0)
    ap.add_argument('--view', default='60,16,50', help='must match the data: car radius, max cars, ped radius')
    ap.add_argument('--perceived', type=int, default=0, help='data built from the ego perception (occlusion + memory)')
    ap.add_argument('--speed_noise', type=float, default=0.0, help='std (m/s) of noise on the ego-speed input')
    ap.add_argument('--speed_drop', type=float, default=0.0, help='prob. of replacing the ego-speed input with -1 (unknown)')
    ap.add_argument('--upweight', type=float, default=1.0, help='loss weight for start-moving samples (v<0.5, label plan >3 m)')
    ap.add_argument('--init', default='', help='warm-start checkpoint')
    ap.add_argument('--max_steps', type=int, default=0, help='cap on optimizer steps (schedule length)')
    a = ap.parse_args()
    torch.set_num_threads(8); torch.manual_seed(0); np.random.seed(0)
    t0 = time.time()
    parts = [np.load(f) for f in a.data.split(',')]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    d['stopd'] = add_stopd(d)
    ep = d['episode']; val = (ep % 20) == 0
    tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
    va_idx = va_idx[np.random.permutation(len(va_idx))[:20000]]
    print(f'samples train {len(tr_idx)} val {len(va_idx)} prep {time.time() - t0:.0f}s', flush=True)
    vw = [float(x) for x in a.view.split(',')]
    cfg = dict(d=a.d, layers=a.layers, route_feat=bool(a.route_feat), view=vw[0], max_cars=int(vw[1]), ped_r=vw[2], perceived=bool(a.perceived))
    net = Student(**cfg)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location='cpu')['state'])
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(d['wps']), 1, 2), np.float32), d['wps']], 1), axis=1), axis=-1).sum(-1)
    d['w'] = np.where((d['ego'][:, 3] < 0.5) & (plen > 3.0), a.upweight, 1.0).astype(np.float32)
    print(f"start-moving samples: {int(((d['ego'][:, 3] < 0.5) & (plen > 3.0)).sum())} of {len(plen)} (weight {a.upweight})", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_ep = len(tr_idx) // a.bs; total = steps_per_ep * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    log = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), data=a.data,
               n_train=int(len(tr_idx)), n_val=int(len(va_idx)), params=sum(p.numel() for p in net.parameters()), epochs=[])
    log_path = a.out.replace('.pt', '_log.json')
    t_train = time.time(); stop = False; gstep = 0
    for e in range(a.epochs):
        net.train(); perm = np.random.permutation(tr_idx); tl = []
        for k in range(steps_per_ep):
            if gstep >= total:
                stop = True; break
            ii = perm[k * a.bs:(k + 1) * a.bs]
            b, y = batch(d, ii); wt = torch.from_numpy(d['w'][ii])
            toks, pad = build_tokens(b, noise=0.2 if a.aug else 0.0, drop=0.05 if a.aug else 0.0, route_feat=bool(a.route_feat),
                                     sig_range=vw[0] + 20, speed_noise=a.speed_noise, speed_drop=a.speed_drop)
            pred = net(toks, pad)
            loss = ((pred - y).abs().mean(dim=(1, 2)) * wt).sum() / wt.sum()
            gstep += 1
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tl.append(loss.item())
            if (time.time() - t_train) / 60 > a.minutes:
                stop = True; break
        net.eval(); vl, ade, fde = [], [], []
        with torch.no_grad():
            for k in range(0, len(va_idx), 2048):
                b, y = batch(d, va_idx[k:k + 2048]); toks, pad = build_tokens(b, route_feat=bool(a.route_feat), sig_range=vw[0] + 20)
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
