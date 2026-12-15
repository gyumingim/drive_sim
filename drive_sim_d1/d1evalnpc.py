"""d1 NPC-diverse eval set (EVAL-NPC; fresh seeds 6,500,000,000+, never used for training/selection; separate from e1's EVAL-R2 which has
standard NPCs). NPC personalities d1world.PMIX_EVAL (normal 45 %, aggressive 20 %, hesitant 20 %, rolling-stop rule breaker 15 %).
python d1evalnpc.py --student CKPT --name NAME [--procs N]  (CKPT '' = expert) -> data/eval_s/NAME_npc.json"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import d1run, d1world

B = 6_500_000_000
SLICES = [('npc_uns_t', 'uns', False, '', 300), ('npc_uns_h', 'uns', True, '', 100), ('npc_uns_aw', 'uns', False, 'allstop', 200),
          ('npc_uny', 'uny', False, '', 150), ('npc_uny_aw', 'uny', False, 'allstop', 50), ('npc_rot_t', 'rot', False, '', 100),
          ('npc_rot_h', 'rot', True, '', 50), ('npc_obs_t', 'obs', False, '', 100), ('npc_obs_h', 'obs', True, '', 50)]
FAM_OF = dict(uns='uns', uny='y5', rot='rot', obs='obs')


def job(a):
    sl, fam, held, ctrl, seed, ck = a
    try:
        r = d1run.run_ep(fam, seed, held, ctrl, ck, pmix=d1world.PMIX_EVAL)
        return sl, dict(seed=seed, out=r['out'], m=r['m'], tags=r['tags'], events=r['events'], sec=r['sec'])
    except Exception as e:
        return sl, dict(seed=seed, out='error', error=repr(e)[:300])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', default=''); ap.add_argument('--name', required=True); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args(); t0 = time.time()
    fn = f'data/eval_s/{a.name}_npc.json'
    if os.path.exists(fn):
        print('NPC skip (exists)', fn); sys.exit(0)
    if a.student and not os.path.exists(a.student):
        print('missing checkpoint', a.student); sys.exit(2)
    os.makedirs('data/eval_s', exist_ok=True)
    jobs = [(sl, fam, held, ctrl, B + 1_000_000 * i + j, a.student) for i, (sl, fam, held, ctrl, n) in enumerate(SLICES) for j in range(n)]
    res = {}
    with Pool(a.procs) as p:
        for sl, row in p.imap_unordered(job, jobs, chunksize=1):
            res.setdefault(sl, []).append(row)
    errs = sum(r['out'] == 'error' for rows in res.values() for r in rows)
    famof = {sl: FAM_OF[f] for sl, f, *_ in SLICES}
    fam = {}
    for sl, rows in res.items():
        fam.setdefault(famof[sl], []).extend(rows)
    ft = {f: dict(n=len(r), ok=sum(x['out'] == 'ok' for x in r), fault=sum(x['out'] == 'fault' for x in r), timeout=sum(x['out'] == 'timeout' for x in r),
                  red=sum(x['out'] == 'red' for x in r), success=round(sum(x['out'] == 'ok' for x in r) / len(r), 4)) for f, r in fam.items()}
    out = dict(name=a.name, ckpt=a.student or 'expert', suite='EVAL-NPC', created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_d1',
               inputs=dict(ckpt=a.student or 'expert', pmix=d1world.PMIX_EVAL, pers=d1world.PERS, slices=SLICES, seed0=B), errors=errs,
               families=ft, sets={sl: dict(family=famof[sl], per_seed=sorted(rows, key=lambda r: r['seed'])) for sl, rows in res.items()},
               seconds=round(time.time() - t0))
    json.dump(out, open(fn, 'w', encoding='utf-8'), ensure_ascii=False, default=str)
    print(json.dumps(ft), 'errors', errs, flush=True)
    if errs:
        sys.exit(5)
