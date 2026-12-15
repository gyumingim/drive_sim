"""e1 DEV evaluation of the expert (training-range shapes, DEV seeds 3.1e9-3.2e9 only). Flags from the environment.
python dev_eval.py --name NAME [--n 300] [--procs 12] -> dev/NAME.json (per-episode rows with diag features + summary)"""
import argparse, json, os, time, collections
from multiprocessing import Pool
import diag_e1
D = 3_100_000_000
# (slice, family, kind, what, seed0, held, ctrl)
DEV = [('d_obs', 'obs', 'scen', 'obs', D + 1_000_000, False, ''), ('d_uns', 'uns', 'scen', 'uns', D + 2_000_000, False, ''),
       ('d_unsaw', 'uns', 'scen', 'uns', D + 3_000_000, False, 'allstop'), ('d_rot', 'rot', 'scen', 'rot', D + 4_000_000, False, ''),
       ('d_clo', 'clo', 'scen', 'clo', D + 5_000_000, False, ''), ('d_aly', 'aly', 'scen', 'aly', D + 6_000_000, False, ''),
       ('d_sch', 'sch', 'scen', 'sch', D + 7_000_000, False, ''), ('d_sig', 'sig', 'gmap', 'rand', D + 8_000_000, None, ''),
       ('d_y5', 'y5', 'gmap', 'y5', D + 9_000_000, None, '')]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--procs', type=int, default=12); ap.add_argument('--only', default='')
    a = ap.parse_args(); t0 = time.time()
    sl = [x for x in DEV if not a.only or x[0] in a.only.split(',')]
    jobs = [(s, k, w, s0 + i, h, c) for s, f, k, w, s0, h, c in sl for i in range(a.n)]
    rows = []
    with Pool(a.procs, initializer=diag_e1._init) as p:
        for r in p.imap_unordered(diag_e1.run_one, jobs, chunksize=1):
            rows.append(r)
    rows.sort(key=lambda r: (r['slice'], r['seed']))
    summ = {}
    for s, *_ in sl:
        o = collections.Counter(r['out'] for r in rows if r['slice'] == s); summ[s] = dict(o)
    out = dict(name=a.name, created=time.strftime('%Y-%m-%d %H:%M:%S'), flags={k: v for k, v in os.environ.items() if k.startswith('EXPERT_FIX')},
               inputs=dict(slices=sl, n=a.n), summary=summ, rows=rows, seconds=round(time.time() - t0))
    os.makedirs('dev', exist_ok=True)
    json.dump(out, open(f'dev/{a.name}.json', 'w', encoding='utf-8'), ensure_ascii=False, default=str)
    print('DEV', a.name, json.dumps(summ), f'{time.time() - t0:.0f}s', flush=True)
