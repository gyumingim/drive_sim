"""d1 STEP 1a: hard-scene mining scan. The r2 students drive TRAINING-range intersection seeds (held=False, seeds 6,100,000,000+, never
used for eval); every episode that ends 'fault' or 'timeout' for ANY student becomes a mining seed (jobs json for d1gen.py --mode mine).
python d1mine.py --students a,b,c --names x,y,z --out data/mine/mine_jobs.json --procs 10 [--n_uns 1200 --n_uny 600 --n_rot 600 --max_seeds 200]"""
import argparse, json, os, time
import numpy as np
from multiprocessing import Pool
import d1run

B = 6_100_000_000


def job(a):
    fam, seed, ctrl, ck, name = a
    try:
        r = d1run.run_ep(fam, seed, False, ctrl, ck)
        return dict(fam=fam, seed=seed, ctrl=ctrl, name=name, out=r['out'], events=r['events'])
    except Exception as e:
        return dict(fam=fam, seed=seed, ctrl=ctrl, name=name, error=repr(e)[:300])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--students', required=True); ap.add_argument('--names', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n_uns', type=int, default=1200); ap.add_argument('--n_uny', type=int, default=0); ap.add_argument('--n_rot', type=int, default=600)
    ap.add_argument('--aw_frac', type=float, default=0.4); ap.add_argument('--max_seeds', type=int, default=200); ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    seeds = []
    for i, (fam, n) in enumerate((('uns', a.n_uns), ('uny', a.n_uny), ('rot', a.n_rot))):
        for j in range(n):
            s = B + 10_000_000 * i + j
            ctrl = 'allstop' if fam in ('uns', 'uny') and np.random.default_rng(s).uniform() < a.aw_frac else ''
            seeds.append((fam, s, ctrl))
    jobs = [(f, s, c, ck, nm) for f, s, c in seeds for ck, nm in zip(a.students.split(','), a.names.split(','))]
    with Pool(a.procs) as p:
        rows = list(p.imap_unordered(job, jobs, chunksize=2))
    bad = {}
    for r in rows:
        if r.get('out') in ('fault', 'timeout'):
            bad.setdefault((r['fam'], r['seed'], r['ctrl']), []).append((r['name'], r['out']))
    # priority: faults first (the target weakness), then timeouts; within each, seeds failed by more students first
    order = sorted(bad.items(), key=lambda kv: (-sum(o == 'fault' for _, o in kv[1]), -len(kv[1]), kv[0][1]))
    pick = order[:a.max_seeds]
    json.dump([[f, s, c] for (f, s, c), _ in pick], open(a.out, 'w'))
    summ = {nm: {fam: dict(n=sum(1 for r in rows if r['name'] == nm and r['fam'] == fam),
                           fault=sum(1 for r in rows if r['name'] == nm and r['fam'] == fam and r.get('out') == 'fault'),
                           timeout=sum(1 for r in rows if r['name'] == nm and r['fam'] == fam and r.get('out') == 'timeout')) for fam in ('uns', 'uny', 'rot')}
            for nm in a.names.split(',')}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=vars(a), seed_ranges=dict(uns=B, uny=B + 10_000_000, rot=B + 20_000_000),
                n_bad=len(bad), n_pick=len(pick), picked=[dict(fam=f, seed=s, ctrl=c, who=w) for (f, s, c), w in pick], summary=summ,
                errors=[r for r in rows if 'error' in r][:20], seconds=round(time.time() - t0))
    json.dump(info, open(a.out.replace('.json', '_info.json'), 'w'), indent=1, default=str)
    print(json.dumps(dict(n_bad=len(bad), n_pick=len(pick), summary=summ)), flush=True)
