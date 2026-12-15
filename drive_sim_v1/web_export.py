"""Export held-out (val) episodes for the web 'AI map' mode: per frame cams PNG (2x3: FL F FR / RL R RR) + BEV PNG (GT | LSS | IPM).
Out app/bev/data/<seed>/NNN_cam.png, NNN_bev.png, app/bev/data/catalog.json"""
import json, os, time, numpy as np, torch
from PIL import Image
import world as W
from bevnet import BevNet
torch.set_num_threads(3)
SEEDS = [2920000000, 2920000001, 2920000002, 2920000007, 2920000010, 2920000013, 2920000017, 2920000019]
models = {}
for lift in ('lss', 'ipm'):
    ck = torch.load(f'ckpt/{lift}/last.pt', map_location='cpu'); m = BevNet('app/rig6.json', lift); m.load_state_dict(ck['model']); m.eval(); models[lift] = (m, ck['step'])
cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['data/eps/val_*.npz', 'ckpt/lss/last.pt', 'ckpt/ipm/last.pt'],
           steps={k: v[1] for k, v in models.items()}, cams=['front_left', 'front', 'front_right', 'rear_left', 'rear', 'rear_right'], eps=[])
for seed in SEEDS:
    d = np.load(f'data/eps/val_{seed}.npz'); od = f'app/bev/data/{seed}'; os.makedirs(od, exist_ok=True)
    x = torch.from_numpy(d['img']).permute(0, 1, 4, 2, 3).float() / 255
    with torch.no_grad():
        P = {k: torch.cat([m(x[i:i + 16]).sigmoid() for i in range(0, len(x), 16)]).numpy() for k, (m, _) in models.items()}
    y = d['bev'].astype(bool); iou = {}
    for k in P:
        p = P[k] > 0.5; iou[k] = ((p & y).sum((0, 2, 3)) / np.maximum((p | y).sum((0, 2, 3)), 1)).round(3).tolist()
    for i in range(len(x)):
        im = d['img'][i]
        cam = np.concatenate([np.concatenate([im[1], im[0], im[2]], 1), np.concatenate([im[4], im[3], im[5]], 1)], 0)
        Image.fromarray(cam).save(f'{od}/{i:03d}_cam.png')
        gap = np.full((160, 8, 3), 7, np.uint8); up = lambda a: np.kron(a, np.ones((2, 2, 1), np.uint8))
        bev = np.concatenate([up(W.bev_rgb(d['bev'][i])), gap, up(W.bev_rgb(P['lss'][i])), gap, up(W.bev_rgb(P['ipm'][i]))], 1)
        Image.fromarray(bev).save(f'{od}/{i:03d}_bev.png')
    cat['eps'].append(dict(seed=seed, fam=str(d['fam']), n=len(x), t=d['t'].tolist(), iou=iou))
    print(seed, str(d['fam']), len(x), iou, flush=True)
json.dump(cat, open('app/bev/data/catalog.json', 'w'), ensure_ascii=False)
