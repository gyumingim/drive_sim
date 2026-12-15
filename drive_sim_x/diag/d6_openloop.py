"""Open-loop error of s1 on its own training data (s1_d0 expert states, s1_d2 DAgger states): obstacle-pass and turn-around samples."""
import sys, numpy as np, torch
sys.path.insert(0, '.')
import train_s, scen, model
torch.set_num_threads(4)
net = model.load_student('data/student_s1.pt')
for f in ['data/s1_d0.npz', 'data/s1_d2.npz']:
    d = train_s.load(f)
    src = d['src']; wps = d['wps']; ego = d['ego']
    def pred(idx):
        out = []
        with torch.no_grad():
            for k in range(0, len(idx), 2048):
                ii = np.sort(idx[k:k + 2048]); t, p = train_s.tokens_s(d, ii); out.append(net(t, p).numpy())
        return np.concatenate(out)
    rng = np.random.default_rng(0)
    # ---- obstacle
    obs = np.where(src == 2)[0]
    lat = np.abs(wps[obs, :, 1]).max(1)
    grp = {'obs: lane-borrow samples (label max|y|>1 m)': obs[lat > 1.0], 'obs: other': obs[lat <= 1.0]}
    for name, idx in grp.items():
        idx = np.sort(rng.permutation(idx)[:12000]); y = wps[idx]; p = pred(idx)
        e = np.linalg.norm(p - y, axis=-1)
        k = np.abs(y[:, :, 1]).argmax(1); r = np.arange(len(idx)); sg = np.sign(y[r, k, 1])
        under = (p[r, k, 1] - y[r, k, 1]) * sg     # <0 : student moves less sideways than the expert
        val = (d['episode'][idx] % 20) == 0
        print(f'{f} {name}: n {len(idx)} ADE {e.mean():.2f} | lateral err at the max-shift waypoint: mean {under.mean():+.2f} median {np.median(under):+.2f} '
              f'p10 {np.percentile(under, 10):+.2f}; share undershoot >0.35 m {np.mean(under < -0.35):.2f}, >0.7 m {np.mean(under < -0.7):.2f} | val-only ADE {e[val].mean():.2f} under {under[val].mean():+.2f} (n {val.sum()})')
    # ---- turn-around
    man = np.where(d['man'] > 0)[0]
    if len(man):
        y = wps[man]; p = pred(man); e = np.linalg.norm(p - y, axis=-1)
        def dirn(w):
            nrm = np.linalg.norm(w, axis=-1); out = np.zeros(len(w))
            for i in range(len(w)):
                mv = np.where(nrm[i] > 0.2)[0]
                out[i] = 0 if not len(mv) else (-1 if w[i, mv[0], 0] < -0.05 else 1)
            return out
        dy, dp = dirn(y), dirn(p)
        print(f'{f} turn-around (man): n {len(man)} ADE {e.mean():.2f} err@0.5s {e[:,0].mean():.2f} @1s {e[:,1].mean():.2f} @2s {e[:,3].mean():.2f} @4s {e[:,7].mean():.2f}; '
              f'label dir: fwd {np.mean(dy==1):.2f} rev {np.mean(dy==-1):.2f} still {np.mean(dy==0):.2f}; controller direction mismatch {np.mean(dy!=dp):.2f} '
              f'(label rev -> pred not rev {np.mean(dp[dy==-1]!=-1) if (dy==-1).any() else float("nan"):.2f}; label fwd -> pred not fwd {np.mean(dp[dy==1]!=1):.2f}; label still -> pred moves {np.mean(dp[dy==0]!=0) if (dy==0).any() else float("nan"):.2f})')
        # label path length vs pred path length (does the student stop at the cusp?)
        ly = np.linalg.norm(y[:, 1], axis=-1); lp = np.linalg.norm(p[:, 1], axis=-1)
        near = ly < 0.3
        print(f'      near-cusp samples (label 1 s point < 0.3 m away): n {near.sum()}, student 1 s point distance: median {np.median(lp[near]):.2f} p90 {np.percentile(lp[near], 90):.2f}')
