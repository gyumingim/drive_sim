"""Pack data/eps/{split}_*.npz into memmaps data/{split}_img.npy (N,6,96,160,3) u8, data/{split}_bev.npy (N,5,80,80) u8, data/{split}_meta.json."""
import glob, json, sys, time, numpy as np
split = sys.argv[1]
fs = sorted(glob.glob(f'data/eps/{split}_*.npz'))
fs = [f for f in fs if not f.endswith('.tmp.npz')]
ns = [len(np.load(f)['t']) for f in fs]; N = sum(ns)
I = np.lib.format.open_memmap(f'data/{split}_img.npy', 'w+', np.uint8, (N, 6, 96, 160, 3))
B = np.lib.format.open_memmap(f'data/{split}_bev.npy', 'w+', np.uint8, (N, 5, 80, 80))
meta = []; k = 0
for f, n in zip(fs, ns):
    d = np.load(f); I[k:k + n] = d['img']; B[k:k + n] = d['bev']
    meta += [dict(seed=int(d['seed']), t=int(t), fam=str(d['fam']), pose=[round(float(v), 3) for v in p]) for t, p in zip(d['t'], d['pose'])]; k += n
I.flush(); B.flush()
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), split=split, n_frames=N, n_episodes=len(fs), inputs=f'data/eps/{split}_*.npz',
               pos_rate=dict(zip(['drivable', 'lane', 'stop_cw', 'vehicle', 'ped'], np.asarray(B[::7]).reshape(-1, 5, 6400).mean((0, 2)).round(4).tolist())),
               frames=meta), open(f'data/{split}_meta.json', 'w'))
print(split, 'frames', N, 'episodes', len(fs))
