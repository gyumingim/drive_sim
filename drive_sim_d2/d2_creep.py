"""d2 creep diagnostic (offline, held-out val split: episode % 20 == 0, never trained on).
States: unsignalised-intersection stop-line zone (src uns, drive mode, -1.5 < stopd < 3 m, |v| < 1.5 m/s) = the r1data 'zone'.
Expert label class from its 4-s plan length L: WAIT L < 0.5 m, GO L >= 3.0 m, MID otherwise.
AMBIGUOUS = zone states whose episode has both a WAIT and a GO label within +-3 samples (+-0.6 s) -> the go/wait boundary.
Per model: executed plan length distribution, CREEP = share of executed plans in [0.5, 3.0) m (neither waiting nor going),
mean |L_pred - L_expert|, class agreement; multi-modal models also: P(go) = score mass on modes whose plan length >= 3 m, share of
ambiguous states with 0.2 <= P(go) <= 0.8 (the model 'knows' it is ambiguous) and the creep share among those.
python d2_creep.py --files i,j --models name=ckpt,... --out logs/creep_X.json [--src uns]"""
import argparse, json, time
import numpy as np
import torch
import r1data, train_s, scen
import model as mdl

WAIT, GO = 0.5, 3.0


def plen(w):
    return np.linalg.norm(np.diff(np.concatenate([np.zeros(w.shape[:-2] + (1, 2)), w], -2), axis=-2), axis=-1).sum(-1)


def cls(L):
    return np.where(L < WAIT, 0, np.where(L >= GO, 2, 1))


def states(d, srcs):
    val = (d['episode'] % 20) == 0
    src_ok = np.isin(d['src'], [scen.FAMILIES.index(s) for s in srcs])
    zone = val & src_ok & (d['man'] == 0) & (d['stopd'] > -1.5) & (d['stopd'] < 3.0) & (np.abs(d['ego'][:, 3]) < 1.5)
    L = plen(d['wps']); c = cls(L)
    ep = d['episode']; n = len(ep); amb = np.zeros(n, bool)
    vi = np.where(val & src_ok)[0]
    for i in np.where(zone)[0]:
        lo, hi = max(0, i - 3), min(n, i + 4)
        same = ep[lo:hi] == ep[i]; cc = c[lo:hi][same]
        amb[i] = (cc == 0).any() and (cc == 2).any()
    return np.where(zone)[0], np.where(amb)[0], L, c


def stats(Lp, Le, ce, pgo=None):
    cp = cls(Lp)
    o = dict(n=int(len(Lp)), creep=round(float(((Lp >= WAIT) & (Lp < GO)).mean()), 4), wait=round(float((cp == 0).mean()), 4), go=round(float((cp == 2).mean()), 4),
             mae_len=round(float(np.abs(Lp - Le).mean()), 3), agree=round(float((cp == ce).mean()), 4), mean_len=round(float(Lp.mean()), 3),
             len_q=[round(float(x), 2) for x in np.quantile(Lp, [0.1, 0.25, 0.5, 0.75, 0.9])] if len(Lp) else [])
    if pgo is not None and len(pgo):
        unsure = (pgo >= 0.2) & (pgo <= 0.8)
        o.update(pgo_mean=round(float(pgo.mean()), 3), unsure=round(float(unsure.mean()), 4),
                 creep_when_unsure=round(float(((Lp >= WAIT) & (Lp < GO))[unsure].mean()), 4) if unsure.any() else None)
    return o


def run_model(net, d, idx, bs=2048):
    out, pg = [], []
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            tk, pd = train_s.tokens_s(d, idx[k:k + bs])
            if getattr(net, 'mm', 0):
                traj, logit = net.modes(tk, pd); p = torch.softmax(logit, 1)
                top = traj[torch.arange(len(traj)), logit.argmax(1)]
                go = torch.tensor(plen(net.anchors.numpy()) >= GO)
                ml = torch.tensor(plen(traj.numpy()) >= GO)                 # mode's own (anchor+offset) length
                pg.append((p * ml.float()).sum(1).numpy()); out.append(top.numpy())
            else:
                out.append(net(tk, pd).numpy())
    return plen(np.concatenate(out)), (np.concatenate(pg) if pg else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', default=''); ap.add_argument('--models', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--src', default='uns'); ap.add_argument('--r2_files', type=int, default=1); ap.add_argument('--max_n', type=int, default=20000)
    a = ap.parse_args()
    torch.set_num_threads(3)
    ALLF = r1data.FILES + (r1data.R2_FILES if a.r2_files else [])
    files = ALLF if not a.files else [ALLF[int(i)] for i in a.files.split(',')]
    d, _ = r1data.load_all(files, log=lambda m: print(m, flush=True))
    zi, ai, L, c = states(d, a.src.split(','))
    rng = np.random.default_rng(0)
    if len(zi) > a.max_n:
        zi = np.sort(rng.choice(zi, a.max_n, replace=False))
    res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_d2/d2_creep.py', files=[f[0] for f in files], src=a.src,
               n_zone=int(len(zi)), n_amb=int(len(ai)), expert=dict(zone=stats(L[zi], L[zi], c[zi]), amb=stats(L[ai], L[ai], c[ai])), models={})
    for spec in a.models.split(','):
        name, ck = spec.split('=', 1)
        net = mdl.load_student(ck)
        r = {}
        for tag, ii in (('zone', zi), ('amb', ai)):
            Lp, pg = run_model(net, d, ii)
            r[tag] = stats(Lp, L[ii], c[ii], pg)
        res['models'][name] = dict(ckpt=ck, **r); print(name, json.dumps(r), flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('CREEP DONE', a.out, flush=True)
