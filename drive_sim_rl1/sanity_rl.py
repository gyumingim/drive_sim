"""rl1 SANITY 1: reward vs behaviour on the fixed sanity set (seeds 95,000,000.. +N, mix rl.MIX, training-range layouts; NOT EVAL-R1).
Drivers: expert, r2 (zero head = mean policy), r2 + exploration noise (initial RL policy, std SIG0), random offsets (u ~ N(0,1)), still (zero plan).
python sanity_rl.py [--n 240 --procs 14] -> logs/sanity_rl.json"""
import argparse, json, time
from multiprocessing import Pool
import numpy as np
import rl, rl_head
from train_rl import summ

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=240); ap.add_argument('--procs', type=int, default=14)
    a = ap.parse_args(); t0 = time.time()
    hs = rl_head.RLHead().state_dict()
    drivers = dict(expert=('det', True), r2=('det', False), r2_explore=('sample', False), random=('noise', False), still=('still', False))
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(base='data/student_r2.pt', seeds=f'95000000..+{a.n}', mix=rl.MIX,
               reward=dict(prog=rl.R_PROG, stop=rl.R_STOP, ok=rl.R_OK, fault=rl.R_FAULT, unavoid=rl.R_UNAV, off=rl.R_OFF, timeout=rl.R_TO, jerk=rl.R_JERK)), drivers={})
    with Pool(a.procs, initializer=rl._init, initargs=('data/student_r2.pt',)) as p:
        for name, (mode, ex) in drivers.items():
            jobs = [(rl.src_of(95_000_000 + i), 95_000_000 + i, mode, hs, False, ex, 11 * i + 5) for i in range(a.n)]
            rs = p.map(rl.job, jobs, chunksize=2)
            err = [r for r in rs if 'error' in r]; rs = [r for r in rs if 'error' not in r]
            s = summ(rs); s['errors'] = len(err); s['per_ep'] = [[r['seed'], r['out'], r['ret']] for r in rs]
            out['drivers'][name] = s
            print(name, json.dumps({k: v for k, v in s.items() if k != 'per_ep'}), f'{time.time() - t0:.0f}s', flush=True)
    json.dump(out, open('logs/sanity_rl.json', 'w', encoding='utf-8'), ensure_ascii=False)
