"""d2 extra labels for M3 (ChauffeurNet-style collision loss): other agents' FUTURE boxes, built only from a training npz itself
(so they can be regenerated from any (re)labelled data file, e.g. d1's).

How: inside one episode the samples are consecutive sim states (every `every` sim steps, DT 0.1 s -> 0.2 s with every=2).
The stored observation has no agent ids, so tracks are re-associated between consecutive samples:
  car j at sample i is predicted forward by its own speed/yaw (dt) and matched to the nearest car at sample i+1 (gate 1.5 m, yaw 0.6 rad);
  pedestrians the same with their velocity (gate 1.0 m). Greedy, one-to-one.
For each sample, the KF nearest agents within R_KEEP m (cars and pedestrians together) get their future pose at t + 0.5 k s (k=1..8,
same times as the plan waypoints), linearly interpolated between samples, stored in the EGO frame of that sample (x, y, yaw) float16.
A future step is valid only if the track is unbroken up to it (episode end / perception drop -> invalid, no penalty there).
Drivable area: NOT stored. It is derived at training time from the lane centerline tables already inside every npz (tab_lane_pts),
see d2_geom.offroad_pen.

Output per input npz: labels/<rel with / -> __>_fut.npz  keys fut (N,KF,8,3) f16, fut_m (N,KF) uint8 bitmask over the 8 horizons,
fut_kind (N,KF) int8 (0 none, 1 car, 2 ped); + _info.json (created, input path/size/mtime, every, dt, stats).
python d2_labels.py --files rel1,rel2,... --procs 3 [--root S] [--out labels]"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

KF = 6            # agents kept per sample
NH = 8            # horizons 0.5 .. 4.0 s
R_KEEP = 40.0     # m, only agents this close to the ego at t are kept
DT = 0.1
S_DEF = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _match(P0, P1, gate, yaw0=None, yaw1=None, ygate=0.6):
    """greedy one-to-one nearest match of predicted positions P0 (n,2) to P1 (m,2). returns idx (n,) in P1 or -1."""
    n, m = len(P0), len(P1); out = np.full(n, -1, np.int64)
    if n == 0 or m == 0:
        return out
    D = np.linalg.norm(P0[:, None] - P1[None], axis=-1)
    if yaw0 is not None:
        D = np.where(np.abs(wrap(yaw0[:, None] - yaw1[None])) > ygate, np.inf, D)
    D = np.where(D > gate, np.inf, D)
    order = np.argsort(D, axis=None)
    used0, used1 = np.zeros(n, bool), np.zeros(m, bool)
    for f in order:
        i, j = divmod(int(f), m)
        if not np.isfinite(D[i, j]):
            break
        if used0[i] or used1[j]:
            continue
        out[i] = j; used0[i] = used1[j] = True
    return out


def episode_futures(ego, cars, cm, peds, pm, dt):
    """one episode (T samples). returns fut (T,KF,8,3) f32 ego frame, fm (T,KF) bitmask, kind (T,KF), n_match stats."""
    T = len(ego)
    # agent lists per sample: [x, y, yaw, speed, vx, vy, kind]
    A = []
    for t in range(T):
        c = cars[t][cm[t] > 0.5]; p = peds[t][pm[t] > 0.5]
        ca = np.stack([c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 3] * np.cos(c[:, 2]), c[:, 3] * np.sin(c[:, 2]), np.ones(len(c))], 1) if len(c) else np.zeros((0, 7))
        sp = np.linalg.norm(p[:, 2:4], axis=1) if len(p) else np.zeros(0)
        pa = np.stack([p[:, 0], p[:, 1], np.arctan2(p[:, 3], p[:, 2]), sp, p[:, 2], p[:, 3], np.full(len(p), 2.0)], 1) if len(p) else np.zeros((0, 7))
        A.append(np.concatenate([ca, pa], 0))
    # links t -> t+1
    nxt = []
    for t in range(T - 1):
        a0, a1 = A[t], A[t + 1]; lk = np.full(len(a0), -1, np.int64)
        for kd, gate in ((1.0, 1.5), (2.0, 1.0)):
            i0 = np.where(a0[:, 6] == kd)[0]; i1 = np.where(a1[:, 6] == kd)[0]
            if len(i0) and len(i1):
                pred = a0[i0, :2] + a0[i0, 4:6] * dt
                mm = _match(pred, a1[i1, :2], gate, a0[i0, 2] if kd == 1.0 else None, a1[i1, 2] if kd == 1.0 else None)
                ok = mm >= 0; lk[i0[ok]] = i1[mm[ok]]
        nxt.append(lk)
    nxt.append(np.full(len(A[-1]), -1, np.int64))
    # track ids (a track is a maximal chain of t -> t+1 links; it has no gaps by construction)
    tid = [None] * T; G = 0; start = []
    for t in range(T):
        ids = np.full(len(A[t]), -1, np.int64)
        if t > 0:
            for i, j in enumerate(nxt[t - 1]):
                if j >= 0:
                    ids[j] = tid[t - 1][i]
        for j in np.where(ids < 0)[0]:
            ids[j] = G; G += 1; start.append(t)
        tid[t] = ids
    TR = np.full((max(G, 1), T, 3), np.nan, np.float32); end = np.zeros(max(G, 1), np.int64)
    for t in range(T):
        if len(A[t]):
            TR[tid[t], t] = A[t][:, :3]; end[tid[t]] = t
    fut = np.zeros((T, KF, NH, 3), np.float32); fm = np.zeros((T, KF), np.uint8); kind = np.zeros((T, KF), np.int8)
    hs = np.arange(1, NH + 1) * 0.5 / dt          # horizon in samples (e.g. 2.5, 5, ...)
    lo = np.floor(hs).astype(np.int64); hi = np.ceil(hs).astype(np.int64); fr = (hs - lo).astype(np.float32)
    slot_t, slot_k, slot_g = [], [], []
    for t in range(T):
        a = A[t]
        if len(a) == 0:
            continue
        d = np.hypot(a[:, 0] - ego[t, 0], a[:, 1] - ego[t, 1]); o = [i for i in np.argsort(d) if d[i] < R_KEEP][:KF]
        for slot, i in enumerate(o):
            slot_t.append(t); slot_k.append(slot); slot_g.append(tid[t][i]); kind[t, slot] = int(a[i, 6])
    if slot_t:
        st_, sk, sg = np.array(slot_t), np.array(slot_k), np.array(slot_g)
        tl = st_[:, None] + lo[None]; th = st_[:, None] + hi[None]                      # (M,NH)
        valid = th <= end[sg][:, None]
        tl = np.minimum(tl, T - 1); th = np.minimum(th, T - 1)
        P0 = TR[sg[:, None], tl]; P1 = TR[sg[:, None], th]                             # (M,NH,3)
        x = P0[..., 0] * (1 - fr) + P1[..., 0] * fr; y = P0[..., 1] * (1 - fr) + P1[..., 1] * fr
        yw = P0[..., 2] + fr * wrap(P1[..., 2] - P0[..., 2])
        ex, ey, eyaw = ego[st_, 0][:, None], ego[st_, 1][:, None], ego[st_, 2][:, None]
        c, s = np.cos(eyaw), np.sin(eyaw); dx, dy = x - ex, y - ey
        F = np.stack([c * dx + s * dy, -s * dx + c * dy, wrap(yw - eyaw)], -1)
        F = np.where(valid[..., None], F, 0.0)
        fut[st_, sk] = F
        fm[st_, sk] = (valid.astype(np.uint8) << np.arange(NH, dtype=np.uint8)[None]).sum(1).astype(np.uint8)
        nall = len(st_); nlink = int(valid.sum())
    else:
        nall = nlink = 0
    return fut, fm, kind, dict(agents=nall, links=nlink)


def out_path(rel, root, out):
    return os.path.join(out, rel.replace('/', '__').replace('\\', '__')[:-4] + '_fut.npz')


def build_file(args):
    rel, root, out, every = args
    t0 = time.time(); f = os.path.join(root, rel); op = out_path(rel, root, out)
    st = os.stat(f)
    if os.path.exists(op):
        inf = json.load(open(op[:-4] + '_info.json'))
        if inf.get('input_size') == st.st_size and inf.get('input_mtime') == int(st.st_mtime):
            return dict(file=rel, skipped=True)
    p = np.load(f)
    ego, cars, cm, peds, pm, ep = p['ego'], p['cars'], p['car_m'], p['peds'], p['ped_m'], p['episode']
    mp = p['map'] if 'map' in p.files else ep
    if every is None:
        ip = f[:-4] + '_info.json'; every = 2
        if os.path.exists(ip):
            argv = json.load(open(ip, encoding='utf-8')).get('argv') or []
            if '--every' in argv:
                every = int(argv[argv.index('--every') + 1])
    dt = every * DT
    N = len(ego); FUT = np.zeros((N, KF, NH, 3), np.float16); FM = np.zeros((N, KF), np.uint8); KD = np.zeros((N, KF), np.int8)
    brk = np.r_[0, np.where((ep[1:] != ep[:-1]) | (mp[1:] != mp[:-1]))[0] + 1, N]
    tot = dict(agents=0, links=0, episodes=len(brk) - 1)
    # dt check: ego displacement between consecutive samples vs v*dt (forward driving, moving)
    dd = np.hypot(np.diff(ego[:, 0]), np.diff(ego[:, 1])); vv = np.abs(ego[:-1, 3]) * dt; same = (ep[1:] == ep[:-1]) & (vv > 1.0)
    ratio = float(np.median(dd[same] / vv[same])) if same.any() else None
    for a, b in zip(brk[:-1], brk[1:]):
        fu, fm, kd, stt = episode_futures(ego[a:b], cars[a:b], cm[a:b], peds[a:b], pm[a:b], dt)
        FUT[a:b] = fu; FM[a:b] = fm; KD[a:b] = kd; tot['agents'] += stt['agents']; tot['links'] += stt['links']
    np.savez(op, fut=FUT, fut_m=FM, fut_kind=KD)
    bits = np.unpackbits(FM[..., None], axis=-1, bitorder='little')   # (N,KF,8)
    have = KD > 0
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_d2/d2_labels.py', input=rel, input_size=st.st_size, input_mtime=int(st.st_mtime),
                every=every, dt=dt, dt_check_median_disp_over_vdt=ratio, KF=KF, NH=NH, R_KEEP=R_KEEP, n=N, **tot,
                agents_per_sample=float(have.sum(1).mean()), valid_frac_by_h=[round(float(bits[..., h][have].mean()), 4) if have.any() else 0 for h in range(NH)],
                seconds=round(time.time() - t0, 1))
    json.dump(info, open(op[:-4] + '_info.json', 'w'), indent=1)
    return info


def load_fut(rel, root, out, rows):
    """fut arrays of file `rel` for raw rows `rows` (training loader keeps weight>0 rows only)."""
    z = np.load(out_path(rel, root, out))
    return z['fut'][rows], z['fut_m'][rows], z['fut_kind'][rows]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', required=True, help='comma list of paths relative to --root, or @listfile')
    ap.add_argument('--root', default=S_DEF); ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'labels'))
    ap.add_argument('--procs', type=int, default=3); ap.add_argument('--every', type=int, default=None)
    a = ap.parse_args()
    files = open(a.files[1:]).read().split() if a.files.startswith('@') else a.files.split(',')
    os.makedirs(a.out, exist_ok=True)
    with Pool(min(a.procs, 3)) as p:   # CPU-light: at most 3 workers
        for r in p.imap_unordered(build_file, [(f, a.root, a.out, a.every) for f in files]):
            print(json.dumps({k: r[k] for k in r if k not in ('valid_frac_by_h',)}), flush=True)
    print('LABELS DONE', len(files), flush=True)
