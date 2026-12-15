"""Train BevNet (lift = lss | ipm). Resumable; checkpoint every 500 steps (ckpt/<lift>/last.pt + step_XXXX.pt).
Device per 500-step chunk: GPU only if (a) torch has CUDA, (b) drive_sim_d1/d2 status.json is not a 'train' phase updated < 10 min ago,
(c) nvidia-smi utilization.gpu <= 20 %. Otherwise CPU (3 threads). On GPU: sleep after each step to keep own duty <= ~40 %."""
import argparse, json, os, subprocess, time, math
import numpy as np, torch, torch.nn.functional as F
from bevnet import BevNet
S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
POSW = torch.tensor([1.0, 5.0, 5.0, 3.0, 10.0]).view(1, 5, 1, 1)


def gpu_free():
    why = []
    if not torch.cuda.is_available(): why.append('torch has no CUDA (cpu build)')
    for d in ('drive_sim_d1', 'drive_sim_d2'):
        try:
            st = json.load(open(os.path.join(S, d, 'status.json'), encoding='utf-8'))
            age = time.time() - time.mktime(time.strptime(st['updated'], '%Y-%m-%d %H:%M:%S'))
            if 'train' in st.get('phase', '').lower() and age < 600: why.append(f'{d} training')
        except Exception:
            pass
    try:
        u = int(subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.split()[0])
        if u > 20: why.append(f'gpu util {u}%')
    except Exception as e:
        why.append('nvidia-smi failed')
    return not why, '; '.join(why)


def batch(I, B, idx, dev):
    idx = np.sort(idx)
    x = torch.from_numpy(np.ascontiguousarray(I[idx])).to(dev).permute(0, 1, 4, 2, 3).float() / 255
    y = torch.from_numpy(np.ascontiguousarray(B[idx])).to(dev).float()
    return x, y


def loss_fn(o, y):
    return F.binary_cross_entropy_with_logits(o, y, pos_weight=POSW.to(o.device))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--lift', default='lss'); ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--threads', type=int, default=3)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    out = f'ckpt/{a.lift}'; os.makedirs(out, exist_ok=True); log = open(f'logs/train_{a.lift}.log', 'a', encoding='utf-8')
    P = lambda *s: (print(*s, flush=True), log.write(' '.join(map(str, s)) + '\n'), log.flush())
    I, B = np.load('data/train_img.npy', mmap_mode='r'), np.load('data/train_bev.npy', mmap_mode='r')
    VI, VB = np.load('data/val_img.npy', mmap_mode='r'), np.load('data/val_bev.npy', mmap_mode='r')
    vidx = np.linspace(0, len(VI) - 1, 256).astype(int)
    m = BevNet('app/rig6.json', a.lift); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4)
    step, curve = 0, []
    if os.path.exists(f'{out}/last.pt'):
        ck = torch.load(f'{out}/last.pt', map_location='cpu'); m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step = ck['step']; curve = ck['curve']
        P('resume', step)
    rng = np.random.default_rng(1000 + step)
    P(f'start lift={a.lift} steps={a.steps} bs={a.bs} train_frames={len(I)} val_frames={len(VI)} params={sum(p.numel() for p in m.parameters())}')
    while step < a.steps:
        ok, why = gpu_free(); dev = 'cuda' if ok else 'cpu'
        P(f'chunk {step}->{min(step + 500, a.steps)} device={dev} ({why or "gpu free"})'); m.to(dev)
        for st_ in opt.state.values():
            for k, v in st_.items():
                if torch.is_tensor(v): st_[k] = v.to(dev)
        m.train(); t0 = time.time(); run = []
        for _ in range(min(500, a.steps - step)):
            lr = 1e-4 + 0.5 * (a.lr - 1e-4) * (1 + math.cos(math.pi * step / a.steps))
            for g in opt.param_groups: g['lr'] = lr
            ts = time.time(); x, y = batch(I, B, rng.integers(0, len(I), a.bs), dev)
            loss = loss_fn(m(x), y); opt.zero_grad(); loss.backward(); opt.step(); step += 1; run.append(loss.item())
            if dev == 'cuda': torch.cuda.synchronize(); time.sleep(1.5 * (time.time() - ts))
            if step % 50 == 0:
                P(f'step {step} loss {np.mean(run[-50:]):.4f} lr {lr:.2e} {(time.time() - t0) / len(run):.2f}s/step')
        # quick val loss
        m.eval(); vl = []
        with torch.no_grad():
            for k in range(0, len(vidx), 16):
                x, y = batch(VI, VB, vidx[k:k + 16], dev); vl.append(loss_fn(m(x), y).item())
        curve.append(dict(step=step, train=float(np.mean(run)), val=float(np.mean(vl)), dev=dev, t=time.strftime('%H:%M:%S')))
        P(f'== step {step} train {np.mean(run):.4f} val {np.mean(vl):.4f}')
        ck = dict(model={k: v.cpu() for k, v in m.state_dict().items()}, opt=opt.state_dict(), step=step, curve=curve, lift=a.lift,
                  created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs='data/train_*.npy, app/rig6.json')
        torch.save(ck, f'{out}/last.tmp'); os.replace(f'{out}/last.tmp', f'{out}/last.pt'); torch.save(ck, f'{out}/step_{step:05d}.pt')
    P('DONE', step)
