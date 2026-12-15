"""Phase A closed-loop sanity of the M2 wrapper (NOT a result: d2 diag seeds 6.15e9+, r2 student, old sim/expert).
python d2_m2sanity.py MODE(probe|m2) CKPT TAG N -> logs/m2sanity_TAG_MODE.json (outcomes + per-step cost + filter stats)."""
import json, os, sys, time, glob
mode, ck, tag, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.environ['D2_PATCH'] = mode; os.environ['D2_TAG'] = f'sanity_{tag}_{mode}'
from multiprocessing import Pool
import scen


def job(a):
    import scen_eval, student_s
    student_s.patch_planners()
    fam, seed, ctrl = a
    scen.UNS_CTRL13 = ctrl
    t0 = time.time(); r = scen_eval.run((fam, seed, False, False, ck))
    return dict(fam=fam, seed=seed, ctrl=ctrl, out=r['out'], steps=int(r['m']['steps']), sec=round(time.time() - t0, 2))


if __name__ == '__main__':
    B = 6_150_000_000
    jobs = [('uns', B + i, '') for i in range(N)] + [('uns', B + 10_000 + i, 'allstop') for i in range(N // 2)] + [('obs', B + 20_000 + i, '') for i in range(N // 2)]
    t0 = time.time()
    with Pool(3) as p:
        rows = p.map(job, jobs, chunksize=2)
    st = [json.load(open(f)) for f in glob.glob(f'logs/m2stats/sanity_{tag}_{mode}_*.json')]   # flushed at each new episode (last episode per worker may be missing)
    agg = {k: sum(s[k] for s in st) for k in ('calls', 'filtered', 'replaced', 'stop_used', 'none_safe', 'zone_steps')}
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), mode=mode, ckpt=ck, n=len(rows), wall=round(time.time() - t0, 1),
               ms_per_step=round(1000 * sum(r['sec'] for r in rows) / max(1, sum(r['steps'] for r in rows)), 2),
               outcomes={f: {o: sum(1 for r in rows if r['fam'] + r['ctrl'] == f and r['out'] == o) for o in sorted({r['out'] for r in rows})} for f in sorted({r['fam'] + r['ctrl'] for r in rows})},
               stats=agg, rows=rows)
    json.dump(out, open(f'logs/m2sanity_{tag}_{mode}.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('mode', 'n', 'wall', 'ms_per_step', 'outcomes', 'stats')}), flush=True)
