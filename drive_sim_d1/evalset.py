"""Run one driver on a fixed e1 set. python evalset.py --suite evalr2|evalr1|int2 --student CKPT --name NAME [--procs N]
CKPT '' = expert. Same job/outcome code as EVAL-R1 (evalr1.job). Flags come from the environment and are recorded.
Output data/eval_s/NAME_<suite>.json. FINAL-LOCK is refused (never run in e1)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import scen, evalr1, evalint2, sets_e1
from evalr1 import job, summ, _init

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', required=True); ap.add_argument('--student', default=''); ap.add_argument('--name', required=True)
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args(); t0 = time.time()
    if a.suite == 'final' and os.environ.get('FINAL_LOCK_UNSEAL') != 'YES':
        print('FINAL-LOCK is sealed (touch only once, for the final model).'); sys.exit(3)
    SL = dict(evalr1=evalr1.SLICES, int2=evalint2.SLICES, evalr2=sets_e1.EVAL_R2, final=sets_e1.FINAL_LOCK)[a.suite]
    fn = f'data/eval_s/{a.name}_{a.suite}.json'
    if os.path.exists(fn):
        print('skip (exists)', fn, flush=True); sys.exit(0)
    if a.student and not os.path.exists(a.student):
        print('missing checkpoint', a.student, flush=True); sys.exit(2)
    if a.suite == 'evalr2':
        miss = [f for f in sets_e1.FLAGS if os.environ.get(f) != '1']
        if miss:
            print('EVAL-R2 must run with the fixed sim; flags off:', miss, flush=True); sys.exit(4)
    jobs = [(sl, kind, what, s0 + i, held, ctrl, a.student) for sl, fam, kind, what, s0, n, held, ctrl in SL for i in range(n)]
    order = {'clo': 0, 'rot': 1, 'uns': 2}
    jobs.sort(key=lambda j: order.get(j[0].split('_')[0], 3))
    res = {}
    with Pool(a.procs, initializer=_init) as p:
        for k, (sl, row) in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.setdefault(sl, []).append(row)
            if (k + 1) % 250 == 0:
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
                open(f'logs/progress_{a.name}_{a.suite}.txt', 'w').write(f'{k + 1}/{len(jobs)} {time.strftime("%H:%M:%S")}\n')
    famof = {sl: fam for sl, fam, *_ in SL}
    sets = {sl: dict(family=famof[sl], per_seed=sorted(rows, key=lambda r: r['seed']), summary=summ(rows, famof[sl])) for sl, rows in res.items()}
    fam = {}
    for sl, d in sets.items():
        fam.setdefault(d['family'], []).extend(d['per_seed'])
    ft = {f: dict(summ(r, f), success=round(sum(x['out'] == 'ok' for x in r) / len(r), 4), fault_rate=round(sum(x['out'] == 'fault' for x in r) / len(r), 4)) for f, r in fam.items()}
    tn = sum(v['n'] for v in ft.values()); tf = sum(v['fault'] for v in ft.values())
    tot = dict(summary_score=round(float(np.mean([v['success'] for v in ft.values()])), 4), total_fault=tf, total_n=tn, total_fault_rate=round(tf / tn, 5),
               total_timeout=sum(v['timeout'] for v in ft.values()))
    h, n = sets_e1.digest(SL) if a.suite in ('evalr2', 'final') else (None, len(jobs))
    out = dict(name=a.name, ckpt=a.student or 'expert', suite=a.suite, created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_e1',
               set_sha256=h, inputs=dict(ckpt=a.student or 'expert', slices=[list(x) for x in SL]),
               flags={k: v for k, v in os.environ.items() if k.startswith('EXPERT_FIX') or k in ('CTRL_FIX9', 'PYTHONIOENCODING')},
               families=ft, total=tot, sets=sets, seconds=round(time.time() - t0), cpu_seconds=round(sum(r['sec'] for rows in res.values() for r in rows)))
    os.makedirs('data/eval_s', exist_ok=True)
    json.dump(out, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
    print('EVAL', a.suite, a.name, json.dumps({f: dict(n=v['n'], success=v['success'], fault=v['fault'], timeout=v['timeout']) for f, v in ft.items()}), f'{time.time() - t0:.0f}s', flush=True)
