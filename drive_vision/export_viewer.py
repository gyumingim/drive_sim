"""Export val frames (6-cam mosaic PNG + GT/pred JSON) for index.html.
Usage: python export_viewer.py --ckpt ckpt/bev.pt --episodes 6"""
import argparse, json, os, time
import numpy as np
import torch
from PIL import Image
import model as M
import evaluate as E
import render as R
import sim_snapshot as sim

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'ckpt', 'bev.pt')); ap.add_argument('--episodes', type=int, default=6)
    ap.add_argument('--thr', type=float, default=0.3)
    a = ap.parse_args()
    torch.set_num_threads(4)
    net = M.BEVNet(); ck = torch.load(a.ckpt, map_location='cpu'); net.load_state_dict(ck['model'])
    imgs, lab = E.load_split('val')
    seeds = lab['meta'][:, 0].astype(int)
    pick = list(dict.fromkeys(seeds.tolist()))[:a.episodes]
    idx = np.where(np.isin(seeds, pick))[0]
    dets, lp = E.predict(net, imgs[idx], thr=a.thr)
    od = os.path.join(HERE, 'viewer'); os.makedirs(od, exist_ok=True)
    frames = []
    for k, i in enumerate(idx):
        im = imgs[i]   # order: front, FL, FR, back, BL, BR -> mosaic FL F FR / BL B BR
        mos = np.concatenate([np.concatenate([im[1], im[0], im[2]], 1), np.concatenate([im[4], im[3], im[5]], 1)], 0)
        fn = f'f{int(i):05d}.png'; Image.fromarray(mos).save(os.path.join(od, fn))
        o = lab['objs'][i]; o = o[o[:, 0] >= 0]
        gt = [dict(c=int(r[0]), x=round(float(r[1]), 2), y=round(float(r[2]), 2), yaw=round(float(r[3]), 3), l=float(r[4]), w=float(r[5]),
                   vis=int(r[7]), px=int(r[6])) for r in o]
        pr = [dict(c=int(d[0]), x=round(d[1], 2), y=round(d[2], 2), yaw=round(d[3], 3), l=round(d[4], 2), w=round(d[5], 2), s=round(d[6], 3))
              for d in dets[k]]
        m = lab['meta'][i]; L = lab['lights'][i]
        frames.append(dict(img=fn, seed=int(m[0]), step=int(m[1]), ego=[round(float(v), 3) for v in m[2:6]], route=int(m[6]),
                           gt=gt, pred=pr, light_true=[int(L[0]), int(L[1])], light_pred=[int(v) for v in lp[k]], light_valid=int(L[2]),
                           dist_stop=round(float(lab['dist_stop'][i]), 1)))
    met = json.load(open(os.path.join(HERE, 'metrics_val.json'))) if os.path.exists(os.path.join(HERE, 'metrics_val.json')) else None
    log = json.load(open(os.path.join(HERE, 'ckpt', 'bev_log.json'))) if os.path.exists(os.path.join(HERE, 'ckpt', 'bev_log.json')) else None
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), checkpoint=os.path.abspath(a.ckpt), thr=a.thr, frames=frames,
               map=dict(road_half=sim.ROAD_HALF, leg=sim.LEG, H=sim.H, sw=3.0, stop_d=sim.S_STOP_D, cw=[sim.CW_C - 1.5, sim.CW_C + 1.5]),
               bev_range=M.BEV_R, cams=R.CAMS, metrics=met, train_log=log)
    json.dump(out, open(os.path.join(od, 'frames.json'), 'w'))
    print('exported', len(frames), 'frames from seeds', pick)


if __name__ == '__main__':
    main()
