"""d2 = r2 train_r1_gpu.py + M1 (--mm K --anchors F: multi-modal head, WTA L1 + CE) + M3 (--m3_col/--m3_off: expert-relative
collision / off-road penalties, futures from d2_labels.py). All d2 flags off -> the r2 recipe unchanged (same loss, same RNG stream).
D2_DEVICE=cpu for smoke tests.

r1 GPU path (same recipe as train_r1.py: data, weights, loss_mult, bucket shares/floors, loss, OneCycle lr 7e-4, batch 512, augmentation).
All train arrays + the fixed val set live on the GPU in compact form (positions of cars/peds/objects stored RELATIVE to the ego in float16);
bucket sampling (torch.multinomial + uniform index) and token building run on the GPU -> no per-step CPU gathering.
Crash-safe: every --ckpt_every steps saves model+optimizer+scheduler+RNG to OUT.ckpt (and the eval-compatible OUT.pt); --resume continues.
Run with the CUDA python (Python312). scipy is not installed there: scen.py only needs it for map building -> stubbed here (training never builds maps).
python train_r1_gpu.py --shares logs/shares_r1.json --out data/r1_s0.pt --seed 0 --steps 8000 --resume 1 [--sleep_ms 0] [--verify 1]"""
import argparse, json, os, sys, time, types
if 'scipy' not in sys.modules:
    try:
        import scipy.spatial  # noqa
    except ImportError:
        sp = types.ModuleType('scipy'); sps = types.ModuleType('scipy.spatial'); sps.cKDTree = None; sp.spatial = sps
        sys.modules['scipy'] = sp; sys.modules['scipy.spatial'] = sps
import numpy as np
import torch
import torch.nn.functional as F
import scen, student_s, train_s, r1data
import d2_model, d2_geom, d2_labels
import model as mdl
from model import Student

DEV = torch.device(os.environ.get('D2_DEVICE', 'cuda'))
CUDA = DEV.type == 'cuda'


def _ragged(vals, mask):
    """(N,K,F) values + (N,K) mask -> flat valid rows (M,F), per-sample count, offset (valid entries moved to the front; token order is
    irrelevant to the model: no positional encoding, padded tokens are masked)."""
    m = mask > 0.5; cnt = m.sum(1).astype(np.int64); off = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
    return vals[m], cnt, off


def build_store(d, sel):
    """compact GPU copy of the samples `sel` (numpy indices into d). Returns dict of cuda tensors (index space 0..len(sel)-1).
    Cars and static objects are stored ragged (valid entries only), positions relative to the ego, float16."""
    ego = d['ego'][sel].astype(np.float32); ex, ey = ego[:, 0:1], ego[:, 1:2]
    cars = d['cars'][sel].astype(np.float32); cars[..., 0] -= ex; cars[..., 1] -= ey
    cflat, ccnt, coff = _ragged(cars, d['car_m'][sel]); del cars
    peds = d['peds'][sel].astype(np.float32); peds[..., 0] -= ex; peds[..., 1] -= ey
    pflat, pcnt, poff = _ragged(peds, d['ped_m'][sel]); del peds
    row = d['obj_row'][sel]; hv = row >= 0
    objs = np.zeros((len(sel), 0, 7), np.float32)
    ocnt = np.zeros(len(sel), np.int64); ooff = np.zeros(len(sel), np.int64); oflat = np.zeros((0, 7), np.float32)
    if hv.any():
        ob = d['objs'][row[hv]].astype(np.float32); ob[..., 0] -= ex[hv]; ob[..., 1] -= ey[hv]
        f, c_, o_ = _ragged(ob, d['obj_m'][row[hv]]); del ob
        oflat = f; ocnt[hv] = c_; ooff[hv] = o_
    G = dict(ego=ego, cflat=cflat.astype(np.float16), ccnt=ccnt.astype(np.int16), coff=coff.astype(np.int32), pflat=pflat.astype(np.float16), pcnt=pcnt.astype(np.int16), poff=poff.astype(np.int32),
             lights=d['lights'][sel].astype(np.int8), lane_idx=d['lane_idx'][sel].astype(np.int16), route=d['route'][sel].astype(np.int16),
             map=d['map'][sel].astype(np.int32), cmd=d['cmd'][sel].astype(np.int8), own=d['own'][sel].astype(np.int8), stopd=d['stopd'][sel].astype(np.float32),
             wps=d['wps'][sel].astype(np.float32), nav=d['nav'][sel].astype(np.float16), sdone=d['sdone'][sel].astype(np.float16),
             w=d['w'][sel].astype(np.float32), phase=d['phase'][sel].astype(np.uint8), bucket=d['bucket'][sel].astype(np.int8),
             oflat=oflat.astype(np.float16), ocnt=ocnt.astype(np.int16), ooff=ooff.astype(np.int32))
    if 'fut' in d:   # d2 M3: other agents' future boxes (ego frame) + validity bits + kind
        G['fut'] = d['fut'][sel].astype(np.float16); G['fut_m'] = d['fut_m'][sel]; G['fut_kind'] = d['fut_kind'][sel]
    out = {k: torch.from_numpy(np.ascontiguousarray(v)).to(DEV) for k, v in G.items()}
    out['K_car'] = d['cars'].shape[1]; out['K_ped'] = d['peds'].shape[1]
    rm = d['tab_route_mask'] > 0; out['tab_route_bits'] = torch.from_numpy(np.packbits(rm, axis=-1, bitorder='little')).to(DEV)   # (maps,R,ceil(C/8))
    for k in ('lane_pts', 'lane_type', 'sig_pos', 'sig_head', 'sig_left', 'sig_valid', 'lane_valid'):
        out['tab_' + k] = torch.from_numpy(np.ascontiguousarray(d['tab_' + k])).to(DEV)
    return out


def _gather(flat, cnt, off, K):
    B = cnt.shape[0]; j = torch.arange(K, device=DEV)
    valid = j[None, :] < cnt.long()[:, None]
    fi = (off.long()[:, None] + j[None, :]).clamp(max=max(0, flat.shape[0] - 1))
    if flat.shape[0] == 0:
        return torch.zeros(B, K, 7, device=DEV), valid.float()
    v = flat[fi].float() * valid.unsqueeze(-1).float()
    return v, valid.float()


def rot(x, y, c, s):
    return c * x + s * y, -s * x + c * y


def gtokens(G, idx, noise=0.0, drop=0.0, speed_noise=0.0, sig_range=110.0):
    """GPU equivalent of train_s.tokens_s (same features, same augmentation types)."""
    B = idx.shape[0]
    mi = G['map'][idx].long(); li = G['lane_idx'][idx].long(); lv = li >= 0; li0 = li.clamp(min=0)
    ego = G['ego'][idx]; ex, ey, yaw, v = ego[:, 0], ego[:, 1], ego[:, 2], ego[:, 3]
    c, s = torch.cos(yaw), torch.sin(yaw)
    lane_pts = G['tab_lane_pts'][mi[:, None], li0]                              # (B,40,10,2) world
    lx, ly = rot(lane_pts[..., 0] - ex[:, None, None], lane_pts[..., 1] - ey[:, None, None], c[:, None, None], s[:, None, None])
    lp = torch.stack([lx, ly], -1)
    lane_type = F.one_hot(G['tab_lane_type'][mi[:, None], li0].long(), 3).float()
    lane_route = ((G['tab_route_bits'][mi[:, None], G['route'][idx].long()[:, None], li0 // 8].long() >> (li0 % 8)) & 1).float()
    lane_ok = lv & (G['tab_lane_valid'][mi[:, None], li0] > 0)
    dmin = lp.norm(dim=-1).min(-1).values.masked_fill(~lane_ok, 1e6)
    lane_tok = torch.cat([(lp / mdl.SC).flatten(2), lane_type, lane_route.unsqueeze(-1)], -1)
    near = dmin.topk(mdl.MAX_LANES, dim=1, largest=False).indices
    lane_tok = torch.gather(lane_tok, 1, near.unsqueeze(-1).expand(-1, -1, lane_tok.shape[-1]))
    lane_far = torch.gather(dmin, 1, near) > 60
    cars, cm = _gather(G['cflat'], G['ccnt'][idx], G['coff'][idx], G['K_car']); peds, pm = _gather(G['pflat'], G['pcnt'][idx], G['poff'][idx], G['K_ped'])
    if noise > 0:
        cars[..., :2] += noise * torch.randn_like(cars[..., :2]); peds[..., :2] += noise * torch.randn_like(peds[..., :2])
    if drop > 0:
        cm = cm * (torch.rand_like(cm) > drop).float(); pm = pm * (torch.rand_like(pm) > drop).float()
    cx, cy = rot(cars[..., 0], cars[..., 1], c[:, None], s[:, None]); dyaw = cars[..., 2] - yaw[:, None]
    car_tok = torch.cat([torch.stack([cx, cy], -1) / mdl.SC, torch.cos(dyaw).unsqueeze(-1), torch.sin(dyaw).unsqueeze(-1), cars[..., 3:4] / 10], -1)
    px, py = rot(peds[..., 0], peds[..., 1], c[:, None], s[:, None]); vx, vy = rot(peds[..., 2], peds[..., 3], c[:, None], s[:, None])
    ped_tok = torch.cat([torch.stack([px, py], -1) / mdl.SC, torch.stack([vx, vy], -1) / 2], -1)
    spw = G['tab_sig_pos'][mi]; sx, sy = rot(spw[..., 0] - ex[:, None], spw[..., 1] - ey[:, None], c[:, None], s[:, None]); sp = torch.stack([sx, sy], -1)
    sh = G['tab_sig_head'][mi] - yaw[:, None]
    scol = G['lights'][idx].long().reshape(B, -1)
    sig_tok = torch.cat([sp / mdl.SC, torch.cos(sh).unsqueeze(-1), torch.sin(sh).unsqueeze(-1), F.one_hot(scol, 3).float(), G['tab_sig_left'][mi].unsqueeze(-1)], -1)
    sig_pad = (sp.norm(dim=-1) > sig_range) | (G['tab_sig_valid'][mi] == 0)
    vv = v
    if speed_noise > 0:
        vv = v + speed_noise * torch.randn_like(v) * (v.abs() > 0.05).float()
    ego_t = student_s.ego_tok(vv, G['cmd'][idx].long(), G['stopd'][idx], G['own'][idx].long(), G['nav'][idx].float(), G['sdone'][idx].float()).unsqueeze(1)
    objs, om = _gather(G['oflat'], G['ocnt'][idx], G['ooff'][idx], scen.MAX_OBJ)
    if noise > 0:
        objs[..., :2] += noise * torch.randn_like(objs[..., :2])
    if drop > 0:
        om = om * (torch.rand_like(om) > drop).float()
    ox, oy = rot(objs[..., 0], objs[..., 1], c[:, None], s[:, None]); odyaw = objs[..., 2] - yaw[:, None]
    obj_t = torch.cat([(ox / mdl.SC).unsqueeze(-1), (oy / mdl.SC).unsqueeze(-1), torch.cos(odyaw).unsqueeze(-1), torch.sin(odyaw).unsqueeze(-1),
                       objs[..., 3:5] / 5.0, F.one_hot(objs[..., 5].long(), 7).float(), objs[..., 6:7] / 10.0], -1)
    toks = dict(ego=ego_t, lane=lane_tok, car=car_tok, ped=ped_tok, sig=sig_tok, obj=obj_t)
    pad = dict(ego=torch.zeros(B, 1, dtype=torch.bool, device=DEV), lane=lane_far, car=cm < 0.5, ped=pm < 0.5, sig=sig_pad, obj=om < 0.5)
    return toks, pad


def gpu_util():
    try:
        import subprocess
        r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:
        return f'err {e}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shares', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--lr', type=float, default=7e-4); ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--val_every', type=int, default=500); ap.add_argument('--val_n', type=int, default=20000)
    ap.add_argument('--ckpt_every', type=int, default=500); ap.add_argument('--snap_every', type=int, default=2000)
    ap.add_argument('--aux_weight', type=float, default=0.2); ap.add_argument('--speed_noise', type=float, default=0.3)
    ap.add_argument('--max_share', type=float, default=35.0); ap.add_argument('--max_w', type=float, default=6.0)
    ap.add_argument('--files', default=''); ap.add_argument('--resume', type=int, default=1)
    ap.add_argument('--sleep_ms', type=float, default=0.0, help='pause per step to keep GPU utilisation moderate')
    ap.add_argument('--r2_files', type=int, default=1, help='r2: also load the r1b-driven obstacle DAgger files (bucket obs/dag)')
    ap.add_argument('--tables_only', type=int, default=0, help='print the bucket/family share and loss-share tables, then exit')
    ap.add_argument('--mm', type=int, default=0, help='d2 M1: number of modes (0 = single head, r2 recipe)')
    ap.add_argument('--anchors', default='', help='d2 M1: anchors json (d2_anchors.py)'); ap.add_argument('--cls_w', type=float, default=0.2)
    ap.add_argument('--m3_col', type=float, default=0.0); ap.add_argument('--m3_off', type=float, default=0.0)
    ap.add_argument('--fut_dir', default='labels'); ap.add_argument('--fut_root', default='')
    ap.add_argument('--ref', default='data/student_s12.pt'); ap.add_argument('--verify', type=int, default=0, help='compare GPU tokens/model output with the CPU path, then exit')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
    t0 = time.time(); SH = json.load(open(a.shares, encoding='utf-8')); target = SH['bucket_draw']
    ALLF = r1data.FILES + (r1data.R2_FILES if a.r2_files else [])
    files = ALLF if not a.files else [ALLF[int(i)] for i in a.files.split(',')]
    d, fstats = r1data.load_all(files, log=lambda m: print(m, flush=True))
    M3 = a.m3_col > 0 or a.m3_off > 0
    if a.m3_col > 0:   # attach futures (raw-row aligned side files) -> same keep mask as the loader
        n_ = len(d['w']); d['fut'] = np.zeros((n_, d2_labels.KF, d2_labels.NH, 3), np.float16); d['fut_m'] = np.zeros((n_, d2_labels.KF), np.uint8)
        d['fut_kind'] = np.zeros((n_, d2_labels.KF), np.int8); fut_info = []
        for i, fr in enumerate(files):
            m_ = np.where(d['file'] == i)[0]
            f_, fm_, fk_ = d2_labels.load_fut(fr[0], a.fut_root or r1data.S, a.fut_dir, d['_row'][m_])
            d['fut'][m_] = f_; d['fut_m'][m_] = fm_; d['fut_kind'][m_] = fk_
            fut_info.append(dict(file=fr[0], n=int(len(m_)), with_agents=int((fk_ > 0).any(1).sum())))
        print('FUT attached', json.dumps(fut_info), flush=True)
    val = (d['episode'] % 20) == 0
    LM = SH.get('loss_mult', {})
    fam_i = np.where(d['src'] < 0, 0, d['src'].astype(np.int64) + 1)
    d['w'] = np.minimum(d['w'] * np.array([LM.get(f, 1.0) for f in r1data.FAMS], np.float32)[fam_i], a.max_w).astype(np.float32); del fam_i
    assert float(d['w'].max()) <= a.max_w + 1e-6
    B_ = r1data.BUCKETS
    tr_b = {b: np.where(~val & (d['bucket'] == i))[0] for i, b in enumerate(B_)}
    va_b = {b: np.where(val & (d['bucket'] == i))[0] for i, b in enumerate(B_)}
    p = np.array([target.get(b, 0.0) for b in B_], np.float64)
    if a.files:
        p = np.where([len(tr_b[b]) > 0 for b in B_], p, 0.0)
    for b, pb in zip(B_, p):
        if pb > 0 and len(tr_b[b]) == 0:
            print('ABORT empty bucket', b, flush=True); sys.exit(3)
    p = p / p.sum()
    mw = {b: float(d['w'][tr_b[b]].mean()) if len(tr_b[b]) else 0.0 for b in B_}
    lw = np.array([p[i] * mw[b] for i, b in enumerate(B_)]); lw = lw / lw.sum()
    rows = [dict(bucket=b, n_train=int(len(tr_b[b])), n_val=int(len(va_b[b])), draw=round(100 * p[i], 3), loss=round(100 * lw[i], 3), mean_w=round(mw[b], 3),
                 passes=round(a.steps * a.bs * p[i] / max(1, len(tr_b[b])), 2)) for i, b in enumerate(B_)]
    fams = sorted({b.split('/')[0] for b in B_}, key=lambda f: r1data.FAMS.index(f))
    famt = {f: dict(draw=round(sum(r['draw'] for r in rows if r['bucket'].split('/')[0] == f), 2), loss=round(sum(r['loss'] for r in rows if r['bucket'].split('/')[0] == f), 2)) for f in fams}
    print('BUCKET TABLE'); [print('  ' + json.dumps(r)) for r in rows]; print('FAMILY TABLE', json.dumps(famt), flush=True)
    if max(v['loss'] for v in famt.values()) > a.max_share:
        print('ABORT family loss share', flush=True); sys.exit(3)
    if a.tables_only:
        json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), shares=a.shares, files=[f[0] for f in files], bucket_table=rows, family_table=famt, max_w=float(d['w'].max()),
                       file_stats=fstats), open(a.out, 'w'), indent=1)
        print('TABLES ONLY ->', a.out, flush=True); sys.exit(0)
    vr = np.random.default_rng(12345); vi = []
    for i, b in enumerate(B_):
        k = int(round(a.val_n * p[i]))
        if k and len(va_b[b]):
            vi.append(vr.choice(va_b[b], size=k, replace=len(va_b[b]) < k))
    va_idx = np.sort(np.concatenate(vi))   # identical to train_r1.py (same rng, same buckets)
    tr_all = np.concatenate([tr_b[b] for b in B_]); starts = np.cumsum([0] + [len(tr_b[b]) for b in B_])[:-1]; lens = np.array([len(tr_b[b]) for b in B_])
    sel = np.concatenate([tr_all, va_idx])
    t1 = time.time(); G = build_store(d, sel); CUDA and torch.cuda.synchronize()
    print(f'GPU store {len(sel)} samples, {(torch.cuda.memory_allocated() if CUDA else 0) / 1e9:.2f} GB allocated, build {time.time() - t1:.0f}s; util {gpu_util()}', flush=True)
    ntr = len(tr_all); VA = torch.arange(ntr, len(sel), device=DEV)
    P_ = torch.tensor(p, dtype=torch.float32, device=DEV); ST = torch.tensor(starts, device=DEV); LN = torch.tensor(lens, device=DEV)
    cfg = dict(student_s.CFG)
    ANCH = None
    if a.mm:
        AJ = json.load(open(a.anchors)); ANCH = torch.tensor(np.array(AJ['anchors'], np.float32), device=DEV)
        assert ANCH.shape == (a.mm, 8, 2), ANCH.shape
        cfg['mm'] = a.mm

    if a.verify:   # GPU tokens vs CPU tokens_s on the same samples, same random-init net (no augmentation)
        torch.manual_seed(0); net = Student(**cfg); ii_np = np.sort(np.random.default_rng(3).choice(tr_all, 512, replace=False))
        pos = torch.from_numpy(np.searchsorted(np.argsort(np.argsort(sel)), 0)).to(DEV) if False else None
        inv = {int(x): k for k, x in enumerate(sel)}; gi = torch.tensor([inv[int(x)] for x in ii_np], device=DEV)
        with torch.no_grad():
            tc, pc = train_s.tokens_s(d, ii_np); oc = net(tc, pc)
            netg = Student(**cfg).to(DEV); netg.load_state_dict(net.state_dict())
            tg, pg = gtokens(G, gi); og = netg(tg, pg).cpu()
        rep = dict(max_abs_plan_diff=float((oc - og).abs().max()), mean_abs_plan=float(oc.abs().mean()),
                   tok_diff={k: float((tc[k] - tg[k].cpu()).abs().max()) for k in ('ego', 'car', 'ped', 'sig', 'obj')},
                   pad_mismatch={k: int((pc[k] != pg[k].cpu()).sum()) for k in ('car', 'ped', 'sig', 'obj', 'lane')})
        print('VERIFY', json.dumps(rep), flush=True); sys.exit(0)

    if a.mm:
        net = d2_model.StudentMM(**cfg).to(DEV); net.anchors.copy_(ANCH)
    else:
        net = Student(**cfg).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    log = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), path='gpu', device=torch.cuda.get_device_name(0) if CUDA else 'cpu', torch=torch.__version__,
               env=dict(PYTHONIOENCODING=os.environ.get('PYTHONIOENCODING'), EXPERT_FIX11=scen.EXPERT_FIX11, CTRL_FIX9=scen.CTRL_FIX9, UNS_WIDE12=scen.UNS_WIDE12, ALLWAY13=scen.ALLWAY13),
               init='random (from scratch)', cfg=cfg, d2=dict(mm=a.mm, anchors=a.anchors, anchors_created=(AJ.get('created') if a.mm else None), cls_w=a.cls_w, m3_col=a.m3_col, m3_off=a.m3_off, fut_dir=a.fut_dir), inputs=dict(files=[f[0] for f in files], shares=a.shares, shares_created=SH.get('created')),
               file_stats=fstats, bucket_table=rows, family_table=famt, n_train=int(ntr), vals=[], resumes=[])
    ck = a.out + '.ckpt'; start = 1
    if a.resume and os.path.exists(ck):
        C = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(C['state']); opt.load_state_dict(C['opt']); sched.load_state_dict(C['sched'])
        torch.set_rng_state(C['rng_cpu']); CUDA and torch.cuda.set_rng_state(C['rng_cuda']); log = C['log']; start = C['step'] + 1
        log['resumes'].append(dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), from_step=C['step']))
        print(f'RESUME from step {C["step"]}', flush=True)
    else:
        torch.manual_seed(a.seed); CUDA and torch.cuda.manual_seed(a.seed)   # init above already used seed a.seed via manual_seed before Student()

    def evaluate(m):
        m.eval(); errs, L, Wt, pacc = [], 0.0, 0.0, []; mmacc, wade = [], []
        with torch.no_grad():
            for k in range(0, len(VA), 2048):
                ii = VA[k:k + 2048]; tk, pd = gtokens(G, ii); y = G['wps'][ii]; wt = G['w'][ii]
                if a.mm:   # val loss = the training objective (WTA + cls + aux); ADE below = the executed (top-scored) mode
                    traj, sc, logit = m.modes(tk, pd, with_aux=True); win = d2_model.assign(y, ANCH); ar = torch.arange(len(ii), device=DEV)
                    pred = traj[ar, sc.argmax(1)]; reg = (traj[ar, win] - y).abs().mean(dim=(1, 2)); cce = F.cross_entropy(sc, win, reduction='none')
                    mmacc.append(sc.argmax(1) == win); wade.append((traj[ar, win] - y).norm(dim=-1).mean(1))
                    ce = F.cross_entropy(logit, G['phase'][ii].long(), reduction='none')
                    L += float(((reg + a.cls_w * cce + a.aux_weight * ce) * wt).sum()); Wt += float(wt.sum())
                else:
                    pred, logit = m(tk, pd, with_aux=True)
                    ce = F.cross_entropy(logit, G['phase'][ii].long(), reduction='none')
                    L += float((((pred - y).abs().mean(dim=(1, 2)) + a.aux_weight * ce) * wt).sum()); Wt += float(wt.sum())
                errs.append((pred - y).norm(dim=-1)); pacc.append(logit.argmax(1) == G['phase'][ii].long())
        err = torch.cat(errs); vb = G['bucket'][VA].long(); pa = torch.cat(pacc).float()
        m.train()
        extra = dict(val_mode_acc=round(float(torch.cat(mmacc).float().mean()), 4), val_winner_ade=round(float(torch.cat(wade).mean()), 4)) if mmacc else {}
        return dict(**extra, val_loss=round(L / Wt, 5), val_ade=round(float(err.mean()), 4), val_fde=round(float(err[:, -1].mean()), 4), val_phase_acc=round(float(pa.mean()), 4),
                    val_ade_by_bucket={b: round(float(err[vb == i].mean()), 3) for i, b in enumerate(B_) if bool((vb == i).any())})

    if a.ref and 'ref' not in log and not a.mm:
        c = torch.load(a.ref, map_location='cpu', weights_only=False); rn = Student(**c['cfg']).to(DEV); rn.load_state_dict(c['state'])
        log['ref'] = dict(ckpt=a.ref, **evaluate(rn)); print('REF', json.dumps(log['ref']), flush=True); del rn

    def save(step):
        cpu_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        meta = dict(state=cpu_state, cfg=cfg, d2=log.get('d2'), args=vars(a), epoch=step, step=step, init=None, max_obj=scen.MAX_OBJ)
        torch.save(meta, a.out + '.tmp'); os.replace(a.out + '.tmp', a.out)
        torch.save(dict(state=cpu_state, opt=opt.state_dict(), sched=sched.state_dict(), rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if CUDA else None,
                        step=step, log=log), ck + '.tmp'); os.replace(ck + '.tmp', ck)
        if a.snap_every and step % a.snap_every == 0:
            torch.save(meta, a.out.replace('.pt', f'_st{step}.pt'))
        json.dump(log, open(a.out.replace('.pt', '_log.json'), 'w'), indent=1)

    net.train(); t_seg = time.time(); s_seg = start; tl = []; m3c, m3o = [], []
    for step in range(start, a.steps + 1):
        bk = torch.multinomial(P_, a.bs, replacement=True)
        ii = ST[bk] + (torch.rand(a.bs, device=DEV) * LN[bk]).long().clamp(max=LN[bk] - 1)
        tk, pd = gtokens(G, ii, noise=0.2, drop=0.05, speed_noise=a.speed_noise)
        y = G['wps'][ii]; wt = G['w'][ii]
        if a.mm:
            traj, sc, logit = net.modes(tk, pd, with_aux=True)
            ce = F.cross_entropy(logit, G['phase'][ii].long(), reduction='none')
            lmm, win, _ = d2_model.mm_loss(traj, sc, y, wt, a.cls_w, ANCH)
            loss = lmm + a.aux_weight * (ce * wt).sum() / wt.sum()
            ar = torch.arange(a.bs, device=DEV); top = sc.detach().argmax(1)
            pens = [traj[ar, win], traj[ar, top]]   # M3 on the regressed (winner) mode and on the executed (top-scored) mode
        else:
            pred, logit = net(tk, pd, with_aux=True)
            ce = F.cross_entropy(logit, G['phase'][ii].long(), reduction='none')
            loss = ((pred - y).abs().mean(dim=(1, 2)) * wt).sum() / wt.sum() + a.aux_weight * (ce * wt).sum() / wt.sum()
            pens = [pred]
        if M3:
            for pt in pens:
                if a.m3_col > 0:
                    fv = ((G['fut_m'][ii].long()[..., None] >> torch.arange(8, device=DEV)) & 1) > 0
                    pc = d2_geom.collision_pen(pt, y, G['fut'][ii].float(), fv, G['fut_kind'][ii].long())
                    loss = loss + a.m3_col * (pc * wt).sum() / wt.sum() / len(pens); m3c.append(pc.detach().mean())
                if a.m3_off > 0:
                    lp_, lok_ = d2_geom.lanes_from_tokens(tk['lane'], pd['lane'])
                    po = d2_geom.offroad_pen(pt, y, lp_, lok_)
                    loss = loss + a.m3_off * (po * wt).sum() / wt.sum() / len(pens); m3o.append(po.detach().mean())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tl.append(loss.detach())
        if a.sleep_ms:
            time.sleep(a.sleep_ms / 1000)
        if step % a.val_every == 0 or step == a.steps or step == 100 or step % a.ckpt_every == 0:
            CUDA and torch.cuda.synchronize(); sps = (step - s_seg + 1) / (time.time() - t_seg)
            row = dict(step=step, train_loss=round(float(torch.stack(tl).mean()), 5), m3_col_pen=(round(float(torch.stack(m3c).mean()), 5) if m3c else None), m3_off_pen=(round(float(torch.stack(m3o).mean()), 5) if m3o else None), lr=round(sched.get_last_lr()[0], 7), steps_per_s=round(sps, 2), gpu=gpu_util(), **evaluate(net))
            tl = []; m3c, m3o = [], []; log['vals'].append(row); print(json.dumps(row), flush=True)
            log['steps_done'] = step; save(step); t_seg = time.time(); s_seg = step + 1
    log['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); json.dump(log, open(a.out.replace('.pt', '_log.json'), 'w'), indent=1)
    print('DONE TRAIN', a.out, log.get('steps_done'), 'steps', flush=True)
