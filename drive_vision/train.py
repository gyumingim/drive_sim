"""Train the BEV perception net on CPU. Usage:
  python train.py --minutes 18                      # full run -> ckpt/bev.pt, ckpt/train_log.json
  python train.py --overfit 32 --steps 300 --tag overfit   # sanity: memorise 32 frames
"""
import argparse, json, os, time
import numpy as np
import torch
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=18); ap.add_argument('--steps', type=int, default=10 ** 9)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--overfit', type=int, default=0); ap.add_argument('--tag', default='bev')
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    imgs = np.load(os.path.join(HERE, 'data', 'train_imgs.npy'), mmap_mode='r')
    lab = dict(np.load(os.path.join(HERE, 'data', 'train_labels.npz')))
    n = a.overfit or len(imgs)
    imgs = np.ascontiguousarray(imgs[:n]); objs = lab['objs'][:n]; lights = lab['lights'][:n]
    print('frames', n, 'img bytes', imgs.nbytes, flush=True)
    net = M.BEVNet()
    print('params', sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    budget = a.minutes * 60
    t0 = time.time(); step = 0; log = []; run = {}
    tgt_cache = {}
    def targets(i):
        if i not in tgt_cache:
            tgt_cache[i] = M.make_targets(objs[i])
        return tgt_cache[i]
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(n); ptr = 0; epoch = 0
    while True:
        el = time.time() - t0
        if el > budget or step >= a.steps:
            break
        frac = min(1.0, max(el / budget, step / a.steps))
        lr = a.lr * (min(1.0, (step + 1) / 100)) * (0.5 * (1 + np.cos(np.pi * frac)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g['lr'] = lr
        if ptr + a.bs > n:
            order = rng.permutation(n); ptr = 0; epoch += 1
        idx = np.sort(order[ptr:ptr + a.bs]); ptr += a.bs
        T = [targets(i) for i in idx]
        hm = torch.from_numpy(np.stack([t[0] for t in T])); reg = torch.from_numpy(np.stack([t[1] for t in T]))
        msk = torch.from_numpy(np.stack([t[2] for t in T]))
        li = torch.from_numpy(lights[idx, :2]); lv = torch.from_numpy(lights[idx, 2].astype(np.float32))
        x = torch.from_numpy(imgs[idx])
        net.train()
        out = net(x)
        loss, parts = M.loss_fn(out, hm, reg, msk, li, lv)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        for k, v in parts.items():
            run[k] = 0.98 * run.get(k, v) + 0.02 * v
        step += 1
        if step % 25 == 0 or step == 1:
            rec = dict(step=step, epoch=epoch, sec=round(time.time() - t0, 1), lr=lr, loss=round(loss.item(), 4), **{k: round(v, 4) for k, v in run.items()})
            log.append(rec); print(rec, flush=True)
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), steps=step, epochs=epoch + ptr / n, train_seconds=round(time.time() - t0, 1),
                frames=n, bs=a.bs, lr=a.lr, threads=a.threads, overfit=a.overfit, seed=a.seed,
                bev=dict(range_m=M.BEV_R, lift_cell=M.LIFT_CELL, out_cell=M.OUT_CELL, heights=M.HEIGHTS, feat_c=M.FEAT_C),
                params=sum(p.numel() for p in net.parameters()), data_meta=json.load(open(os.path.join(HERE, 'data', 'train_meta.json')))['created'])
    os.makedirs(os.path.join(HERE, 'ckpt'), exist_ok=True)
    torch.save(dict(model=net.state_dict(), info=info), os.path.join(HERE, 'ckpt', f'{a.tag}.pt'))
    json.dump(dict(info=info, log=log), open(os.path.join(HERE, 'ckpt', f'{a.tag}_log.json'), 'w'), indent=1)
    print('saved', info, flush=True)


if __name__ == '__main__':
    main()
