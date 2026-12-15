"""d1 STEP 3 check: does the EXPERT stay safe around NPC personalities? Expert on DEV seeds 6,600,000,000+ (never eval), same seeds with
standard NPCs vs PMIX_EVAL personalities. Reports outcomes and, for every at-fault crash, the other car's personality and the event.
python d1pers_check.py --out data/pers/pers_check.json --procs 4"""
import argparse, json, os, time
from multiprocessing import Pool
import d1run, d1world

B = 6_600_000_000
SL = [('uns', False, '', 300), ('uns', False, 'allstop', 200), ('uny', False, '', 150), ('rot', False, '', 100), ('obs', False, '', 100)]


def job(a):
    fam, held, ctrl, seed, pm = a
    try:
        r = d1run.run_ep(fam, seed, held, ctrl, '', pmix=d1world.PMIX_EVAL if pm else None)
        return dict(fam=fam, ctrl=ctrl, seed=seed, pmix=pm, out=r['out'], events=r['events'])
    except Exception as e:
        return dict(fam=fam, seed=seed, pmix=pm, out='error', error=repr(e)[:300])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    jobs = [(f, h, c, B + 1_000_000 * i + j, pm) for i, (f, h, c, n) in enumerate(SL) for j in range(n) for pm in (0, 1)]
    with Pool(a.procs) as p:
        rows = list(p.imap_unordered(job, jobs, chunksize=2))
    summ = {}
    for r in rows:
        k = f"{r['fam']}{'_aw' if r.get('ctrl') else ''}|{'pers' if r['pmix'] else 'std'}"
        s = summ.setdefault(k, dict(n=0)); s['n'] += 1; s[r['out']] = s.get(r['out'], 0) + 1
    faults = [r for r in rows if r['out'] == 'fault']
    other = {}
    for r in faults:
        o = str(next((e.get('other') for e in r['events'] if e['type'].startswith('collision')), None)); other[o] = other.get(o, 0) + 1
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(seed0=B, slices=SL, pmix=d1world.PMIX_EVAL, pers=d1world.PERS),
                   summary=summ, fault_other=other, faults=faults, rows=rows, seconds=round(time.time() - t0)), open(a.out, 'w'), default=str, indent=0)
    print(json.dumps(dict(summary=summ, fault_other=other)), flush=True)
