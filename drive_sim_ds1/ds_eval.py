"""ds1 EVAL-R2 runner with distractors. Same jobs / outcome code as drive_sim_s1/evalset.py (evalr1.job), plus ds_inject patches.
python ds_eval.py --driver CKPT|'' --name NAME --cond clean|D-car|D-ped|D-park|D-obj|D-all --sub all|third|ninth [--procs N]
Runs with the drive_sim_s1 code (sys.path + cwd = drive_sim_s1, as evalset.py). Output drive_sim_ds1/data/eval/NAME_COND_SUB.json.
sub: all = 5,400 runs; third = seeds with index i % 3 == 0 in every slice (1,800); ninth = i % 9 == 0 (600).
FINAL-LOCK is never touched (only sets_e1.EVAL_R2 is used)."""
import argparse, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
S1 = os.path.abspath(os.path.join(HERE, '..', 'drive_sim_s1'))
sys.path.insert(0, S1)
os.chdir(S1)
from multiprocessing import Pool
import numpy as np
import evalr1, sets_e1
from evalr1 import summ

_COND = None


def _init(cond, cf):
    evalr1._init()
    sys.path.insert(0, HERE)
    import ds_inject
    ds_inject.install(cond, cf)


def job(a):
    import ds_inject
    sl, row = evalr1.job(a)
    row['ds'] = ds_inject.run_stats()
    return sl, row


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--driver', default=''); ap.add_argument('--name', required=True); ap.add_argument('--cond', required=True)
    ap.add_argument('--sub', default='all', choices=['all', 'third', 'ninth']); ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--cf_every', type=int, default=2)
    a = ap.parse_args(); t0 = time.time()
    out_dir = os.path.join(HERE, 'data', 'eval'); os.makedirs(out_dir, exist_ok=True)
    fn = os.path.join(out_dir, f'{a.name}_{a.cond}_{a.sub}.json')
    if os.path.exists(fn):
        print('skip (exists)', fn, flush=True); sys.exit(0)
    ck = os.path.abspath(os.path.join(HERE, a.driver)) if a.driver and not os.path.isabs(a.driver) else a.driver
    if ck and not os.path.exists(ck):
        print('missing checkpoint', ck, flush=True); sys.exit(2)
    miss = [f for f in sets_e1.FLAGS if os.environ.get(f) != '1']
    if miss or os.environ.get('CTRL_FIX9') != '1':
        print('EVAL-R2 must run with the fixed sim; flags off:', miss, flush=True); sys.exit(4)
    SL = sets_e1.EVAL_R2
    h, nseed = sets_e1.digest(SL)
    assert h.startswith('26f57749'), h
    mod = dict(all=1, third=3, ninth=9)[a.sub]
    jobs = [(sl, kind, what, s0 + i, held, ctrl, ck) for sl, fam, kind, what, s0, n, held, ctrl in SL for i in range(n) if i % mod == 0]
    order = {'clo': 0, 'rot': 1, 'uns': 2}
    jobs.sort(key=lambda j: order.get(j[0].split('_')[0], 3))
    res = {}
    prog = os.path.join(HERE, 'logs', f'progress_{a.name}_{a.cond}_{a.sub}.txt')
    with Pool(a.procs, initializer=_init, initargs=(a.cond, a.cf_every)) as p:
        for k, (sl, row) in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.setdefault(sl, []).append(row)
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
                open(prog, 'w').write(f'{k + 1}/{len(jobs)} {time.strftime("%H:%M:%S")}\n')
    famof = {sl: fam for sl, fam, *_ in SL}
    sets = {sl: dict(family=famof[sl], per_seed=sorted(rows, key=lambda r: r['seed']), summary=summ(rows, famof[sl])) for sl, rows in res.items()}
    fam = {}
    for sl, d in sets.items():
        fam.setdefault(d['family'], []).extend(d['per_seed'])
    ft = {f: dict(summ(r, f), success=round(sum(x['out'] == 'ok' for x in r) / len(r), 4), fault_rate=round(sum(x['out'] == 'fault' for x in r) / len(r), 4)) for f, r in fam.items()}
    tn = sum(v['n'] for v in ft.values()); tf = sum(v['fault'] for v in ft.values())
    tot = dict(summary_score=round(float(np.mean([v['success'] for v in ft.values()])), 4), total_fault=tf, total_n=tn, total_timeout=sum(v['timeout'] for v in ft.values()))
    code = {f: sha(os.path.join(S1, f)) for f in ('sim.py', 'scen.py', 'maps.py', 'scen_eval.py', 'evalr1.py', 'student_s.py', 'sets_e1.py')}
    code['ds_inject.py'] = sha(os.path.join(HERE, 'ds_inject.py')); code['ds_eval.py'] = sha(os.path.abspath(__file__))
    out = dict(name=a.name, ckpt=ck or 'expert', cond=a.cond, sub=a.sub, suite='evalr2', created=time.strftime('%Y-%m-%d %H:%M:%S'),
               set_sha256=h, code_sha16=code, cf_every=a.cf_every,
               flags={k: v for k, v in os.environ.items() if k.startswith('EXPERT_FIX') or k in ('CTRL_FIX9', 'PYTHONIOENCODING', 'STUCK_CUT')},
               families=ft, total=tot, sets=sets, seconds=round(time.time() - t0), cpu_seconds=round(sum(r['sec'] for rows in res.values() for r in rows)))
    json.dump(out, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
    print('DONE', a.name, a.cond, a.sub, json.dumps(tot), f'{time.time() - t0:.0f}s', flush=True)
