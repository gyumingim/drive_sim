"""cyc14 evaluation sets (fresh seeds, see decisions.md 02:03).  python eval14.py --student CKPT --name NAME --set gate|final [--procs N]
CKPT '' = expert. Output data/eval_s/NAME_SET.json: per slice (rot, uns, uns_aw, obs, clo, aly, sch) per-seed rows + summary, env flags, created, inputs.
uns_aw = all-way-stop slice: uns held=False geometry with scen.UNS_CTRL13='allstop' (set inside the worker for that job only)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import scen, scen_eval

SETS = dict(
    gate=[('uns', 9_700_000, 300, True, ''), ('uns_aw', 9_710_000, 100, False, 'allstop'), ('rot', 9_720_000, 100, True, ''),
          ('obs', 9_720_000, 100, True, ''), ('aly', 9_720_000, 100, True, ''), ('sch', 9_720_000, 100, True, ''), ('clo', 9_720_000, 200, True, '')],
    final=[('uns', 960_000, 500, True, ''), ('uns_aw', 961_000, 100, False, 'allstop'), ('rot', 960_000, 200, True, ''), ('obs', 960_000, 200, True, ''),
           ('aly', 960_000, 200, True, ''), ('sch', 960_000, 200, True, ''), ('clo', 960_000, 200, True, '')],
    rchk=[('clo', 9_720_000, 200, True, '')],   # R sanity: the gate clo slice only
    smoke=[('uns', 9_990_100, 4, True, ''), ('uns_aw', 9_990_200, 4, False, 'allstop'), ('clo', 9_990_100, 4, True, '')])
KEYS = scen_eval.KEYS + ['coll_fault']


def job(a):
    sl, seed, held, ctrl, ck = a
    scen.UNS_CTRL13 = ctrl
    fam = 'uns' if sl == 'uns_aw' else sl
    r = scen_eval.run((fam, seed, held, False, ck or None))
    scen.UNS_CTRL13 = ''
    return sl, dict(seed=seed, out=r['out'], m={k: float(r['m'][k]) for k in KEYS if k in r['m']}, tags=r['tags'], det=r.get('det'),
                    ctx=r.get('ctx'), ctrl=r['params'].get('ctrl'), sec=r['sec'])


def summ(rows, sl):
    o = [r['out'] for r in rows]
    s = dict(n=len(rows), ok=o.count('ok'), fault=o.count('fault'), unavoid=o.count('unavoid'), red=o.count('red'), timeout=o.count('timeout'), off=o.count('off'))
    if sl == 'clo':
        tu = [r for r in rows if (r['det'] or {}).get('kind') == 'turnaround']
        s.update(turnaround_n=len(tu), turnaround_ok=sum(r['out'] == 'ok' for r in tu), postturn_viol=sum(r['out'] == 'red' for r in tu),
                 postturn_car_coll=sum(r['m'].get('collision_car', 0) > 0 for r in tu), postturn_car_fault=sum(r['out'] == 'fault' for r in tu))
    if sl in ('uns', 'uns_aw'):
        for t in ('4방향 일시정지', '일시정지(부도로)', '비보호 좌회전', '우선도로'):
            rr = [r for r in rows if t in r['tags']]
            if rr:
                s['by_' + t] = dict(n=len(rr), ok=sum(r['out'] == 'ok' for r in rr), fault=sum(r['out'] == 'fault' for r in rr))
    return s


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', default=''); ap.add_argument('--name', required=True); ap.add_argument('--set', required=True)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args(); t0 = time.time()
    if a.set == 'final' and os.path.exists(f'data/eval_s/{a.name}_final.json'):   # skip existing finals
        print('EVAL13 skip (exists)', a.name, a.set, flush=True); sys.exit(0)
    jobs = [(sl, s0 + i, held, ctrl, a.student) for sl, s0, n, held, ctrl in SETS[a.set] for i in range(n)]
    jobs.sort(key=lambda j: {'clo': 0, 'uns_aw': 1, 'uns': 2}.get(j[0], 3))   # long ones first
    res = {}
    with Pool(a.procs) as p:
        for k, (sl, row) in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.setdefault(sl, []).append(row)
            if (k + 1) % 200 == 0:
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    out = dict(name=a.name, ckpt=a.student or 'expert', set=a.set, created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_x14',
               inputs=dict(ckpt=a.student or 'expert', slices=[dict(slice=sl, seed0=s0, n=n, held=held, ctrl=ctrl) for sl, s0, n, held, ctrl in SETS[a.set]]),
               flags=dict(EXPERT_FIX10=scen.EXPERT_FIX10, EXPERT_A10=scen.EXPERT_A10, EXPERT_FIX11=scen.EXPERT_FIX11, CTRL_FIX9=scen.CTRL_FIX9,
                          UNS_WIDE12=scen.UNS_WIDE12, ALLWAY13=scen.ALLWAY13, UNS_CTRL13_env=os.environ.get('UNS_CTRL13', ''),
                          UNS_CTRL13_slice='allstop for uns_aw only', DUAL11=os.environ.get('DUAL11', '0')),
               sets={sl: dict(per_seed=sorted(rows, key=lambda r: r['seed']), summary=summ(rows, sl)) for sl, rows in res.items()}, seconds=round(time.time() - t0))
    os.makedirs('data/eval_s', exist_ok=True)
    json.dump(out, open(f'data/eval_s/{a.name}_{a.set}.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print('EVAL13', a.name, a.set, json.dumps({sl: {k: v for k, v in d['summary'].items() if not k.startswith('by_')} for sl, d in out['sets'].items()}), f'{time.time() - t0:.0f}s', flush=True)
