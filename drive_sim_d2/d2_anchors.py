"""d2 M1 anchors: k-means of expert plans drawn with the TRAINING bucket shares (train split only, episode % 20 != 0), K-1 free centers + a fixed
'stop' anchor (all zeros). python d2_anchors.py --shares SH.json --K 16 --out data/anchors_K16.json [--n 200000] [--files i,j] [--seed 0]"""
import argparse, json, time
import numpy as np
import r1data, d2_model

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shares', required=True); ap.add_argument('--K', type=int, default=16); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200000); ap.add_argument('--files', default=''); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--r2_files', type=int, default=1)
    a = ap.parse_args()
    SH = json.load(open(a.shares, encoding='utf-8')); target = SH['bucket_draw']
    ALLF = r1data.FILES + (r1data.R2_FILES if a.r2_files else [])
    files = ALLF if not a.files else [ALLF[int(i)] for i in a.files.split(',')]
    d, _ = r1data.load_all(files, log=lambda m: print(m, flush=True))
    tr = (d['episode'] % 20) != 0
    rng = np.random.default_rng(a.seed); B_ = r1data.BUCKETS
    idx_b = {b: np.where(tr & (d['bucket'] == i))[0] for i, b in enumerate(B_)}
    p = np.array([target.get(b, 0.0) if len(idx_b[b]) else 0.0 for b in B_]); p = p / p.sum()
    nb = rng.multinomial(a.n, p)
    sel = np.concatenate([rng.choice(idx_b[b], size=k) for b, k in zip(B_, nb) if k > 0])
    A, cnt = d2_model.kmeans_anchors(d['wps'][sel], a.K, seed=a.seed)
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((a.K, 1, 2)), A], 1), axis=1), axis=-1).sum(-1)
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_d2/d2_anchors.py', shares=a.shares, shares_created=SH.get('created'),
                   files=[f[0] for f in files], K=a.K, n=int(len(sel)), seed=a.seed, anchors=A.tolist(), count=cnt.tolist(), path_len=np.round(plen, 2).tolist(),
                   end_xy=np.round(A[:, -1], 2).tolist(), note='anchor 0 = stop (all zeros, fixed)'), open(a.out, 'w'), indent=1)
    print('ANCHORS', a.out, 'count', cnt.tolist(), 'len', np.round(plen, 1).tolist(), flush=True)
