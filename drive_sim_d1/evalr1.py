"""EVAL-R1: fixed large evaluation suite (definition EVAL_R1.md; never changes). python evalr1.py --student CKPT --name NAME [--procs N] [--frac F]
CKPT '' = expert. Output data/eval_s/NAME_evalr1.json (per slice per-seed rows + summary, env flags, created, inputs).
--frac < 1 (throughput smoke only) runs the first ceil(frac*n) seeds of every slice and writes NAME_evalr1smoke.json."""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import scen, scen_eval

NIGHT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'drive_sim', 'night'))
B = 1_000_000_000
# (slice, family, kind, set/fam, seed0, n, held, ctrl)
SLICES = [
    ('obs_h', 'obs', 'scen', 'obs', B + 10_000_000, 300, True, ''), ('obs_t', 'obs', 'scen', 'obs', B + 11_000_000, 300, False, ''),
    ('uns_h', 'uns', 'scen', 'uns', B + 20_000_000, 400, True, ''), ('uns_t', 'uns', 'scen', 'uns', B + 21_000_000, 400, False, ''),
    ('uns_aw', 'uns', 'scen', 'uns', B + 22_000_000, 250, False, 'allstop'),
    ('rot_h', 'rot', 'scen', 'rot', B + 30_000_000, 250, True, ''), ('rot_t', 'rot', 'scen', 'rot', B + 31_000_000, 250, False, ''),
    ('clo_h', 'clo', 'scen', 'clo', B + 40_000_000, 300, True, ''), ('clo_t', 'clo', 'scen', 'clo', B + 41_000_000, 300, False, ''),
    ('aly_h', 'aly', 'scen', 'aly', B + 50_000_000, 250, True, ''), ('aly_t', 'aly', 'scen', 'aly', B + 51_000_000, 250, False, ''),
    ('sch_h', 'sch', 'scen', 'sch', B + 60_000_000, 250, True, ''), ('sch_t', 'sch', 'scen', 'sch', B + 61_000_000, 250, False, ''),
] + [(f'sig_{m}', 'sig', 'night', m, B + 70_000_000 + 1_000_000 * i, 100, None, '') for i, m in enumerate(['tee', 'skew', 'double', 'narrow', 'curve'])] + \
    [('new_yjunc', 'unseen', 'night', 'yjunc', B + 80_000_000, 250, None, ''), ('new_five', 'unseen', 'night', 'five', B + 81_000_000, 250, None, '')]
FAMILY_ORDER = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
UNS_TAGS = {'4방향 일시정지': 'allway', '일시정지(부도로)': 'minor_stop', '비보호 좌회전': 'unprot_left', '우선도로': 'priority'}
KEYS = scen_eval.KEYS + ['coll_fault']
_ne = None


def _init():
    global _ne
    sys.path.insert(0, NIGHT_DIR)
    import night_eval, student_s
    student_s.patch_planners(); _ne = night_eval


def job(a):
    sl, kind, what, seed, held, ctrl, ck = a
    if kind == 'scen':
        scen.UNS_CTRL13 = ctrl
        r = scen_eval.run((what, seed, held, False, ck or None))
        scen.UNS_CTRL13 = ''
        return sl, dict(seed=seed, out=r['out'], m={k: float(r['m'][k]) for k in KEYS if k in r['m']}, tags=r['tags'], det=r.get('det'),
                        ctx=r.get('ctx'), ctrl=r['params'].get('ctrl'), sec=r['sec'])
    t0 = time.time()
    _, s, row = _ne.job((what, seed, 'stu' if ck else 'expert', ck or None))
    return sl, dict(seed=seed, out=_ne.outcome(row['m']), m=row['m'], tags=row.get('tags'), det=None, ctx=row.get('ctx'), ctrl=None, sec=round(time.time() - t0, 1))


def summ(rows, fam):
    o = [r['out'] for r in rows]; n = len(rows)
    s = dict(n=n, ok=o.count('ok'), fault=o.count('fault'), unavoid=o.count('unavoid'), red=o.count('red'), timeout=o.count('timeout'), off=o.count('off'))
    if fam == 'clo':
        tu = [r for r in rows if (r['det'] or {}).get('kind') == 'turnaround']
        s.update(turnaround_n=len(tu), turnaround_ok=sum(r['out'] == 'ok' for r in tu), postturn_viol=sum(r['out'] == 'red' for r in tu),
                 postturn_fault=sum(r['out'] == 'fault' for r in tu))
    if fam == 'uns':
        for t, k in UNS_TAGS.items():
            rr = [r for r in rows if t in (r['tags'] or [])]
            s['by_' + k] = dict(n=len(rr), ok=sum(r['out'] == 'ok' for r in rr), fault=sum(r['out'] == 'fault' for r in rr))
    return s


def family_table(sets):
    """per family: pooled over its slices. summary score = mean success over the 8 families; total at-fault rate over all episodes."""
    fam = {}
    for sl, d in sets.items():
        f = d['family']; fam.setdefault(f, []).extend(d['per_seed'])
    out = {}
    for f in FAMILY_ORDER:
        if f in fam:
            s = summ(fam[f], f); s['success'] = round(s['ok'] / s['n'], 4); s['fault_rate'] = round(s['fault'] / s['n'], 4); out[f] = s
    tot_n = sum(v['n'] for v in out.values()); tot_f = sum(v['fault'] for v in out.values())
    return out, dict(summary_score=round(float(np.mean([v['success'] for v in out.values()])), 4), total_fault_rate=round(tot_f / max(1, tot_n), 5),
                     total_fault=tot_f, total_n=tot_n, families=len(out))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', default=''); ap.add_argument('--name', required=True)
    ap.add_argument('--procs', type=int, default=8); ap.add_argument('--frac', type=float, default=1.0)
    a = ap.parse_args(); t0 = time.time()
    tag = 'evalr1' if a.frac >= 1 else 'evalr1smoke'
    fn = f'data/eval_s/{a.name}_{tag}.json'
    if tag == 'evalr1' and os.path.exists(fn):
        print('EVALR1 skip (exists)', fn, flush=True); sys.exit(0)
    if a.student and not os.path.exists(a.student):
        print('missing checkpoint', a.student, flush=True); sys.exit(2)
    jobs = [(sl, kind, what, s0 + i, held, ctrl, a.student) for sl, fam, kind, what, s0, n, held, ctrl in SLICES for i in range(int(math.ceil(n * min(1.0, a.frac))))]
    order = {'clo': 0, 'rot': 1, 'uns': 2}
    jobs.sort(key=lambda j: order.get(j[0].split('_')[0], 3))
    res = {}
    with Pool(a.procs, initializer=_init) as p:
        for k, (sl, row) in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.setdefault(sl, []).append(row)
            if (k + 1) % 250 == 0:
                print(f'{k + 1}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    famof = {sl: fam for sl, fam, *_ in SLICES}
    sets = {sl: dict(family=famof[sl], per_seed=sorted(rows, key=lambda r: r['seed']), summary=summ(rows, famof[sl])) for sl, rows in res.items()}
    ft, tot = family_table(sets)
    out = dict(name=a.name, ckpt=a.student or 'expert', suite='EVAL-R1', frac=a.frac, created=time.strftime('%Y-%m-%d %H:%M:%S'), code='drive_sim_r1',
               inputs=dict(ckpt=a.student or 'expert', slices=[dict(slice=sl, family=fam, kind=kind, what=what, seed0=s0, n=n, held=held, ctrl=ctrl) for sl, fam, kind, what, s0, n, held, ctrl in SLICES]),
               flags=dict(EXPERT_FIX10=scen.EXPERT_FIX10, EXPERT_A10=scen.EXPERT_A10, EXPERT_FIX11=scen.EXPERT_FIX11, CTRL_FIX9=scen.CTRL_FIX9,
                          UNS_WIDE12=scen.UNS_WIDE12, ALLWAY13=scen.ALLWAY13, UNS_CTRL13_env=os.environ.get('UNS_CTRL13', ''), UNS_CTRL13_slice='allstop for uns_aw only',
                          PYTHONIOENCODING=os.environ.get('PYTHONIOENCODING')),
               families=ft, total=tot, sets=sets, seconds=round(time.time() - t0), cpu_seconds=round(sum(r['sec'] for rows in res.values() for r in rows)))
    os.makedirs('data/eval_s', exist_ok=True)
    json.dump(out, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
    print('EVALR1', a.name, json.dumps({f: dict(n=v['n'], success=v['success'], fault=v['fault']) for f, v in ft.items()}), json.dumps(tot), f'{time.time() - t0:.0f}s', flush=True)
