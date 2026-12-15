"""rl2 INT-2: NEW pre-registered intersection test set (decisions.md 9; fresh seeds, never used for training or selection). Full-length episodes,
same job code / outcome definition as EVAL-R1 (evalr1.job). python evalint2.py --student CKPT --name NAME [--procs N]  (CKPT '' = expert)
-> data/eval_s/NAME_int2.json"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import scen, evalr1
from evalr1 import job, summ, _init

B2 = 2_000_000_000
SLICES = [('uns2_t', 'uns', 'scen', 'uns', B2 + 10_000_000, 800, False, ''), ('uns2_h', 'uns', 'scen', 'uns', B2 + 20_000_000, 600, True, ''),
          ('uns2_aw', 'uns', 'scen', 'uns', B2 + 30_000_000, 600, False, 'allstop'),
          ('y2_yjunc', 'y5', 'night', 'yjunc', B2 + 40_000_000, 100, None, ''), ('y2_five', 'y5', 'night', 'five', B2 + 50_000_000, 100, None, '')]   # Amendment A4

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', default=''); ap.add_argument('--name', required=True); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args(); t0 = time.time()
    fn = f'data/eval_s/{a.name}_int2.json'
    if os.path.exists(fn):
        print('INT2 skip (exists)', fn, flush=True); sys.exit(0)
    if a.student and not os.path.exists(a.student):
        print('missing checkpoint', a.student, flush=True); sys.exit(2)
    jobs = [(sl, kind, what, s0 + i, held, ctrl, a.student) for sl, fam, kind, what, s0, n, held, ctrl in SLICES for i in range(n)]
    res = {}
    with Pool(a.procs, initializer=_init) as p:
        for k, (sl, row) in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.setdefault(sl, []).append(row)
            if (k + 1) % 200 == 0:
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    famof = {sl: fam for sl, fam, *_ in SLICES}
    sets = {sl: dict(family=famof[sl], per_seed=sorted(rows, key=lambda r: r['seed']), summary=summ(rows, famof[sl])) for sl, rows in res.items()}
    fam = {}
    for sl, d in sets.items():
        fam.setdefault(d['family'], []).extend(d['per_seed'])
    ft = {f: dict(summ(r, f), success=round(sum(x['out'] == 'ok' for x in r) / len(r), 4)) for f, r in fam.items()}
    out = dict(name=a.name, ckpt=a.student or 'expert', suite='INT-2', created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_rl2',
               inputs=dict(ckpt=a.student or 'expert', slices=[dict(slice=sl, family=f, kind=k, what=w, seed0=s0, n=n, held=h, ctrl=c) for sl, f, k, w, s0, n, h, c in SLICES]),
               families=ft, sets=sets, seconds=round(time.time() - t0), cpu_seconds=round(sum(r['sec'] for rows in res.values() for r in rows)))
    json.dump(out, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
    print('INT2', a.name, json.dumps({f: dict(n=v['n'], success=v['success'], fault=v['fault']) for f, v in ft.items()}), f'{time.time() - t0:.0f}s', flush=True)
