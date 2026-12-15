"""Perception metrics on held-out frames. Usage: python evaluate.py --ckpt ckpt/bev.pt --split val
Writes metrics_<split>.json (timestamp, config, checkpoint)."""
import argparse, json, math, os, time
import numpy as np
import torch
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKETS = [(0, 20), (20, 40), (40, 60), (60, 90)]
CLS = ['car', 'ped']


def load_split(split):
    imgs = np.load(os.path.join(HERE, 'data', f'{split}_imgs.npy'), mmap_mode='r')
    lab = dict(np.load(os.path.join(HERE, 'data', f'{split}_labels.npz')))
    return imgs, lab


def gt_list(objs):
    g = objs[(objs[:, 0] >= 0) & (objs[:, 7] > 0) & (np.abs(objs[:, 1]) < M.BEV_R) & (np.abs(objs[:, 2]) < M.BEV_R)]
    return g


@torch.no_grad()
def predict(net, imgs, bs=16, thr=0.3):
    net.eval()
    dets, light = [], []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs]))
        out = net(x)
        dets += M.decode(out, thr=thr)
        light.append(out['light'].argmax(-1).numpy())
    return dets, np.concatenate(light)


def match(dets, gts, cls, max_d=2.0):
    """Greedy by score. Returns list of (gt_idx, det_idx) pairs, unmatched det idx."""
    D = [d for d in dets if d[0] == cls]
    G = gts[gts[:, 0] == cls]
    D = sorted(D, key=lambda d: -d[6])
    used = np.zeros(len(G), bool); pairs = []; fp = []
    for k, d in enumerate(D):
        if len(G):
            dist = np.hypot(G[:, 1] - d[1], G[:, 2] - d[2]); dist[used] = 1e9
            j = int(np.argmin(dist))
            if dist[j] < max_d:
                used[j] = True; pairs.append((G[j], d)); continue
        fp.append(d)
    return pairs, fp, G, used


def bucket(d):
    for k, (a, b) in enumerate(BUCKETS):
        if a <= d < b:
            return k
    return len(BUCKETS) - 1


def metrics(all_dets, labels, light_pred, thr=0.3):
    objs = labels['objs']; res = {}
    for c, name in enumerate(CLS):
        tp = fp = ngt = 0; fp_invis = 0
        bk = {k: dict(gt=0, tp=0, pred=0, ptp=0, pos_err=[], head_err=[]) for k in range(len(BUCKETS))}
        for f in range(len(objs)):
            dets = [d for d in all_dets[f] if d[6] >= thr]
            G = gt_list(objs[f]); allg = objs[f][(objs[f][:, 0] == c)]
            pairs, fps, Gc, used = match(dets, G, c)
            tp += len(pairs); ngt += len(Gc); fp += len(fps)
            for g in Gc:
                bk[bucket(g[8])]['gt'] += 1
            for g, d in pairs:
                b = bk[bucket(g[8])]; b['tp'] += 1
                b['pos_err'].append(math.hypot(g[1] - d[1], g[2] - d[2]))
                b['head_err'].append(abs(math.degrees(math.atan2(math.sin(d[3] - g[3]), math.cos(d[3] - g[3])))))
            for d in [d for d in dets if d[0] == c]:
                bp = bk[bucket(math.hypot(d[1], d[2]))]; bp['pred'] += 1
            for g, d in pairs:
                bk[bucket(math.hypot(d[1], d[2]))]['ptp'] += 1
            inv = allg[allg[:, 7] < 1]
            for d in fps:
                if len(inv) and np.min(np.hypot(inv[:, 1] - d[1], inv[:, 2] - d[2])) < 2.0:
                    fp_invis += 1
        he = sum((b['head_err'] for b in bk.values()), [])
        pe = sum((b['pos_err'] for b in bk.values()), [])
        r = dict(precision=tp / max(tp + fp, 1), recall=tp / max(ngt, 1), n_gt=ngt, tp=tp, fp=fp,
                 fp_on_invisible_gt=fp_invis, pos_err_mean=float(np.mean(pe)) if pe else None,
                 heading_err_mean_deg=float(np.mean(he)) if he else None, heading_err_median_deg=float(np.median(he)) if he else None,
                 heading_flip_rate=float(np.mean(np.array(he) > 90)) if he else None, buckets={})
        for k, (a, b_) in enumerate(BUCKETS):
            b = bk[k]
            r['buckets'][f'{a}-{b_}m'] = dict(n_gt=b['gt'], recall=b['tp'] / max(b['gt'], 1), precision=b['ptp'] / max(b['pred'], 1),
                                              pos_err_mean=float(np.mean(b['pos_err'])) if b['pos_err'] else None,
                                              pos_err_median=float(np.median(b['pos_err'])) if b['pos_err'] else None,
                                              heading_err_median_deg=float(np.median(b['head_err'])) if b['head_err'] else None)
        res[name] = r
    L = labels['lights']; v = L[:, 2] == 1
    ds = labels['dist_stop']
    lr = dict(n_valid=int(v.sum()), acc_main=float((light_pred[v, 0] == L[v, 0]).mean()), acc_left=float((light_pred[v, 1] == L[v, 1]).mean()),
              acc_both=float(((light_pred[v] == L[v, :2]).all(1)).mean()))
    maj = [np.bincount(L[v, k], minlength=3).argmax() for k in (0, 1)]
    lr['majority_baseline_main'] = float((L[v, 0] == maj[0]).mean()); lr['majority_baseline_left'] = float((L[v, 1] == maj[1]).mean())
    lr['by_dist_to_stop'] = {}
    for a, b in [(-5, 10), (10, 25), (25, 40), (40, 70)]:
        m = v & (ds >= a) & (ds < b)
        if m.any():
            lr['by_dist_to_stop'][f'{a}-{b}m'] = dict(n=int(m.sum()), acc_main=float((light_pred[m, 0] == L[m, 0]).mean()),
                                                      acc_left=float((light_pred[m, 1] == L[m, 1]).mean()))
    cm = np.zeros((2, 3, 3), int)
    for k in (0, 1):
        for t, p in zip(L[v, k], light_pred[v, k]):
            cm[k, t, p] += 1
    lr['confusion_main_left_[true][pred]_GYR'] = cm.tolist()
    res['light'] = lr
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'ckpt', 'bev.pt')); ap.add_argument('--split', default='val')
    ap.add_argument('--thr', type=float, default=0.3); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    torch.set_num_threads(4)
    net = M.BEVNet(); ck = torch.load(a.ckpt, map_location='cpu'); net.load_state_dict(ck['model'])
    imgs, lab = load_split(a.split)
    if a.limit:
        imgs = imgs[:a.limit]; lab = {k: v[:a.limit] for k, v in lab.items()}
    t0 = time.time()
    dets, lp = predict(net, imgs, thr=0.1)
    res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), checkpoint=os.path.abspath(a.ckpt), ckpt_info=ck.get('info', {}),
               split=a.split, frames=len(imgs), score_thr=a.thr, match_dist_m=2.0,
               gt_rule='visible (>=3 px in any cam) and |x|,|y| < 60 m (ego frame); buckets by Euclidean distance',
               infer_s_per_frame=round((time.time() - t0) / len(imgs), 4))
    res['at_thr'] = metrics(dets, lab, lp, a.thr)
    res['at_thr_0.5'] = {k: {kk: vv for kk, vv in v.items() if kk in ('precision', 'recall')} for k, v in metrics(dets, lab, lp, 0.5).items() if k != 'light'}
    out = a.out or os.path.join(HERE, f'metrics_{a.split}.json')
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res['at_thr'], indent=1)[:4000])


if __name__ == '__main__':
    main()
