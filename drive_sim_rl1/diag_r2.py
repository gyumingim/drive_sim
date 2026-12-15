"""early side check (NOT the decision): r2_sK on the same fresh diag obstacle seeds as diag/obs_diag.json (obs_h 160, obs_t 80).
python diag_r2.py r2_s3 [procs] -> diag/obs_diag_r2_s3.json"""
import json, sys, time, collections
from multiprocessing import Pool
import diag_obs
def job(a):
    held, seed, name = a
    diag_obs.CK[name] = f'data/{name}.pt'
    mp, z, tr, out, _ = diag_obs.drive(held, seed, name)
    return dict(held=held, seed=seed, name=name, **diag_obs.feats(mp, z, tr, out))
if __name__ == '__main__':
    n = sys.argv[1]; P = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    diag_obs.CK[n] = f'data/{n}.pt'
    jobs = [(True, 1_510_000_000 + i, n) for i in range(160)] + [(False, 1_511_000_000 + i, n) for i in range(80)]
    with Pool(P) as p: res = p.map(job, jobs, chunksize=4)
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(ckpt=f'data/{n}.pt', seeds='as diag/obs_diag.json'), rows=res), open(f'diag/obs_diag_{n}.json', 'w'), indent=0)
    for h in (True, False):
        print(n, 'obs_h' if h else 'obs_t', dict(collections.Counter(r['out'] for r in res if r['held'] == h)))
