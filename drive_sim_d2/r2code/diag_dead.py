"""deadlock signature + approach creep for obstacle timeouts (fresh diag seeds). Output diag/obs_dead.json"""
import json, sys, time, numpy as np
from multiprocessing import Pool
import diag_trace, scen
CK = dict(r1b_s0='data/r1b_s0.pt', r1b_s1='data/r1b_s1.pt', r1b_s2='data/r1b_s2.pt', s12='data/student_s12.pt')
def job(a):
    name, seed, out = a
    rows, m = diag_trace.trace(CK[name], seed, quiet=True)
    last = rows[-1]; pre = last[6]
    opp_stopped = any(v == 0.0 for s, v in pre)
    app = [r for r in rows if -10 < r[1] < 3 and r[3] < 2.5]
    excess = float(np.mean([r[4] - r[5] for r in app])) if app else None
    # first step at which ego is stopped >= 3 s; position then
    st = 0; pos = None
    for r in rows:
        st = st + 1 if r[3] < 0.3 else 0
        if st == 30: pos = r[1]; break
    return dict(name=name, seed=seed, out=out, final_rel=last[1], final_lat=last[2], final_plan_student=last[4], final_plan_expert=last[5],
                opp_stopped_at_end=opp_stopped, deadlock=bool(last[3] < 0.3 and opp_stopped and last[5] < 0.5), approach_plan_excess=excess, stop3s_rel=pos)
if __name__ == '__main__':
    R = json.load(open('diag/obs_diag.json'))['rows']
    jobs = [(r['name'], r['seed'], r['out']) for r in R if r['held'] and r['name'] in CK and (r['out'] == 'timeout' or r['seed'] < 1_510_000_040)]
    with Pool(10) as p: res = p.map(job, jobs, chunksize=1)
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs='diag/obs_diag.json held rows (timeouts + first 40 seeds)', rows=res), open('diag/obs_dead.json', 'w'), indent=0)
    for n in CK:
        to = [r for r in res if r['name'] == n and r['out'] == 'timeout']; ok = [r for r in res if r['name'] == n and r['out'] == 'ok']
        print(n, 'timeouts', len(to), 'deadlock sig', sum(r['deadlock'] for r in to), 'final_rel med', np.median([r['final_rel'] for r in to]) if to else None,
              '| approach excess: timeouts', np.nanmean([r['approach_plan_excess'] for r in to if r['approach_plan_excess'] is not None]) if to else None,
              'ok', np.nanmean([r['approach_plan_excess'] for r in ok if r['approach_plan_excess'] is not None]),
              '| stop3s_rel ok med', np.median([r['stop3s_rel'] for r in ok if r['stop3s_rel'] is not None]) if any(r['stop3s_rel'] is not None for r in ok) else None,
              'n_ok_stopped3s', sum(r['stop3s_rel'] is not None for r in ok), '/', len(ok))
