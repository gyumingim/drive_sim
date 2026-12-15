"""cycle-6 diag: why did turn-around take 82 % of the s3 iter2 loss? man samples per episode and x40 (stopped & start-moving) samples."""
import numpy as np
for f in ('data/s2_d2.npz', 'data/s3_d1.npz', 'data/s3_d2.npz'):
    p = np.load(f); man = p['man'] > 0; ep = p['episode']; ego = p['ego']; wps = p['wps']; n = len(wps)
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    sm = (np.abs(ego[:, 3]) < 0.5) & (plen > 3.0); turn = man | (p['cmd'] == 3)
    w = np.where(sm, 5.0, 1.0) * np.where(turn, 8.0, 1.0) * np.where((p['src'] == 2) & (np.abs(wps[:, :, 1]).max(1) > 1.0), 6.0, 1.0)
    u, c = np.unique(ep[man], return_counts=True)
    print(f, 'samples', n, 'man', int(man.sum()), 'episodes with man', len(u), 'man samples/episode median', int(np.median(c)), 'max', int(c.max()), 'episodes >300 man samples', int((c > 300).sum()), 'their share of man samples', round(float(c[c > 300].sum() / c.sum()), 2))
    print('   x40 samples (turn & start-moving)', int((turn & sm).sum()), 'weight share of file: turn', round(float(w[turn].sum() / w.sum()), 3), 'x40 part', round(float(w[turn & sm].sum() / w.sum()), 3), 'man & |v|<0.5', round(float((man & (np.abs(ego[:, 3]) < 0.5)).sum() / max(1, man.sum())), 2))
