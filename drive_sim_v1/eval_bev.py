"""Val IoU per class (whole val split, threshold 0.5), LSS vs IPM, + ablation: one camera blacked out (front, rear).
Sector IoU = only BEV cells within +-35 deg of that camera's direction (where the lost camera mattered most). Out logs/eval.json + logs/eval.md"""
import json, math, time, numpy as np, torch
from bevnet import BevNet, NB, BEV_M, BEV_RES
torch.set_num_threads(3)
CL = ['drivable', 'lane', 'stop_cw', 'vehicle', 'ped']
VI, VB = np.load('data/val_img.npy', mmap_mode='r'), np.load('data/val_bev.npy', mmap_mode='r')
rig = json.load(open('app/rig6.json', encoding='utf-8'))['cams']
r_ = np.arange(NB) + 0.5; X = BEV_M / 2 - r_[:, None] * BEV_RES + 0 * r_[None]; Y = BEV_M / 2 - r_[None] * BEV_RES + 0 * r_[:, None]
ANG = np.degrees(np.arctan2(Y, X))
def sector(yaw): return np.abs((ANG - yaw + 180) % 360 - 180) <= 35
def run(lift, black=None):
    ck = torch.load(f'ckpt/{lift}/last.pt', map_location='cpu'); m = BevNet('app/rig6.json', lift); m.load_state_dict(ck['model']); m.eval()
    I = np.zeros((5,)); U = np.zeros((5,)); Is = np.zeros((5,)); Us = np.zeros((5,))
    sec = sector(rig[black]['yaw']) if black is not None else None
    with torch.no_grad():
        for k in range(0, len(VI), 32):
            x = torch.from_numpy(np.ascontiguousarray(VI[k:k + 32])).permute(0, 1, 4, 2, 3).float() / 255
            if black is not None: x[:, black] = 0
            p = (m(x).sigmoid() > 0.5).numpy(); y = VB[k:k + 32].astype(bool)
            I += (p & y).sum((0, 2, 3)); U += (p | y).sum((0, 2, 3))
            if sec is not None: Is += (p & y)[:, :, sec].sum((0, 2)); Us += (p | y)[:, :, sec].sum((0, 2))
    out = dict(iou=dict(zip(CL, (I / np.maximum(U, 1)).round(4).tolist())), step=ck['step'])
    if sec is not None: out['sector_iou'] = dict(zip(CL, (Is / np.maximum(Us, 1)).round(4).tolist()))
    return out
R = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['data/val_img.npy', 'data/val_bev.npy', 'ckpt/lss/last.pt', 'ckpt/ipm/last.pt'], n_val=len(VI), res={})
for lift in ('lss', 'ipm'):
    R['res'][lift] = run(lift)
    for b in (0, 3):
        R['res'][f'{lift}_black_{rig[b]["name"]}'] = run(lift, b)
    # sector IoU with all cameras for reference
    print(lift, R['res'][lift], flush=True)
for lift in ('lss', 'ipm'):   # reference sector IoU with all cameras on
    for b in (0, 3):
        ck = None
R['pos_rate_val'] = dict(zip(CL, np.asarray(VB[::5]).reshape(-1, 5, NB * NB).mean((0, 2)).round(4).tolist()))
json.dump(R, open('logs/eval.json', 'w'), indent=1)
md = ['| class | ' + ' | '.join(R['res']) + ' |', '|---' * (len(R['res']) + 1) + '|']
for c in CL: md.append(f'| {c} | ' + ' | '.join(f"{R['res'][k]['iou'][c]:.3f}" for k in R['res']) + ' |')
md.append('| mIoU | ' + ' | '.join(f"{np.mean(list(R['res'][k]['iou'].values())):.3f}" for k in R['res']) + ' |')
open('logs/eval.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
