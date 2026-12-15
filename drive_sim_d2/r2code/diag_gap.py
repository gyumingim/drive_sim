"""missed gaps: steps near the zone line (rel -12..+3 m, ego slow) where the expert label says GO (plan > 3 m) but the student plan < 1 m.
Timeouts AND successes of each driver on diag seeds (held). Output diag/obs_gap.json"""
import json, time, numpy as np
from multiprocessing import Pool
import diag_trace
CK = dict(r1b_s0='data/r1b_s0.pt', r1b_s1='data/r1b_s1.pt', r1b_s2='data/r1b_s2.pt', s12='data/student_s12.pt')
def job(a):
    name, seed, out = a
    rows, m = diag_trace.trace(CK[name], seed, quiet=True)
    near = [r for r in rows if -12 < r[1] < 3 and r[3] < 1.5]
    go = [r for r in near if r[5] > 3]; miss = [r for r in go if r[4] < 1.0]
    # first missed-gap episode before the ego got stuck
    return dict(name=name, seed=seed, out=out, near=len(near), expert_go=len(go), missed=len(miss), first_miss_t=miss[0][0] if miss else None)
if __name__ == '__main__':
    R = json.load(open('diag/obs_diag.json'))['rows']
    jobs = [(r['name'], r['seed'], r['out']) for r in R if r['held'] and r['name'] in CK and (r['out'] == 'timeout' or r['seed'] < 1_510_000_040)]
    with Pool(10) as p: res = p.map(job, jobs, chunksize=1)
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs='diag/obs_diag.json held rows', rows=res), open('diag/obs_gap.json', 'w'), indent=0)
    for n in CK:
        for o in ('timeout', 'ok'):
            rr = [r for r in res if r['name'] == n and r['out'] == o]
            if rr: print(n, o, len(rr), 'eps with missed gap', sum(r['missed'] > 0 for r in rr), 'mean missed steps', round(np.mean([r['missed'] for r in rr]), 1), 'mean expert-go steps', round(np.mean([r['expert_go'] for r in rr]), 1))
