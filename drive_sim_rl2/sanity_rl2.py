"""rl2 SANITY (before any training). Seeds: sanity range 260,000,000+ (never used elsewhere).
A) short-start validity: for su / saw / sy5 (N seeds each: 260,000,000 / 260,100,000 / 260,200,000 + j) the SAME map is driven in the short
   window and in the full window (short.FULL_OF) by the expert and by r2. Pass: expert success short >= full - 5 pp per source, r2 likewise,
   no spawn-in-collision (collision within the first 5 steps) in short windows.
B) reward ordering on short-start episodes (seeds 260,300,000 + i, short-only mix): expert > r2 > r2+exploration > random > still (mean return).
python sanity_rl2.py [--n 150 --nb 240 --procs 13] -> logs/sanity_rl2.json (exit 1 if a check fails)"""
import argparse, json, sys, time
from multiprocessing import Pool
import numpy as np
import rl, rl_head, short

SHORT_MIX = [('su', 0.40), ('saw', 0.20), ('sy5', 0.15)]


def summ(rs):
    o = [r['out'] for r in rs]; n = len(rs)
    return dict(n=n, ok=o.count('ok'), fault=o.count('fault'), unavoid=o.count('unavoid'), timeout=o.count('timeout'), red=o.count('red'),
                off=o.count('off'), success=round(o.count('ok') / max(1, n), 4), ret=round(float(np.mean([r['ret'] for r in rs])), 4),
                still=round(float(np.mean([r['still_frac'] for r in rs])), 3), steps=round(float(np.mean([r['steps'] for r in rs])), 1),
                sec=round(float(np.mean([r['sec'] for r in rs])), 2), early_coll=sum(r.get('early_coll', 0) for r in rs))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=150); ap.add_argument('--nb', type=int, default=240)
    ap.add_argument('--procs', type=int, default=13)
    a = ap.parse_args(); t0 = time.time()
    hs = rl_head.RLHead().state_dict()
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(base='data/student_r2.pt', validity_seeds={s: 260_000_000 + 100_000 * k for k, s in enumerate(short.SHORT)},
               n=a.n, order_seeds=f'260300000..+{a.nb}', short_mix=SHORT_MIX, reward=dict(prog=rl.R_PROG, stop=rl.R_STOP, ok=rl.R_OK, fault=rl.R_FAULT,
               unavoid=rl.R_UNAV, off=rl.R_OFF, timeout=rl.R_TO, jerk=rl.R_JERK), sig0=rl_head.SIG0, gate_b0=rl_head.GATE_B0), validity={}, order={}, checks={})
    fails = []
    with Pool(a.procs, initializer=rl._init, initargs=('data/student_r2.pt',)) as p:
        for k, src in enumerate(short.SHORT):
            seeds = [260_000_000 + 100_000 * k + j for j in range(a.n)]
            V = {}
            for win, s in (('short', src), ('full', short.FULL_OF[src])):
                for drv, (mode, ex) in dict(expert=('det', True), r2=('r2', False)).items():
                    rs = p.map(rl.job, [(s, sd, mode, None, False, ex, 0) for sd in seeds], chunksize=2)
                    err = [r for r in rs if 'error' in r]; rs = [r for r in rs if 'error' not in r]
                    V[f'{drv}_{win}'] = dict(summ(rs), errors=len(err), err_ex=err[:2], per_ep=[[r['seed'], r['out']] for r in rs])
            out['validity'][src] = V
            for drv in ('expert', 'r2'):
                d = V[f'{drv}_short']['success'] - V[f'{drv}_full']['success']
                if d < -0.05:
                    fails.append(f'{src} {drv} short success {V[drv + "_short"]["success"]} < full {V[drv + "_full"]["success"]} - 5 pp')
            if V['expert_short']['early_coll'] or V['r2_short']['early_coll']:
                fails.append(f'{src} spawn-in-collision')
            print(src, {k2: {k3: v[k3] for k3 in ('success', 'fault', 'timeout', 'red', 'steps', 'sec', 'early_coll', 'errors')} for k2, v in V.items()}, f'{time.time() - t0:.0f}s', flush=True)
        seeds = [260_300_000 + i for i in range(a.nb)]
        drivers = dict(expert=('det', True), r2=('det', False), r2_explore=('sample', False), random=('noise', False), still=('still', False))
        for name, (mode, ex) in drivers.items():
            jobs = [(short.src_of(sd, SHORT_MIX), sd, mode, hs, False, ex, 11 * i + 5) for i, sd in enumerate(seeds)]
            rs = p.map(rl.job, jobs, chunksize=2)
            err = [r for r in rs if 'error' in r]; rs = [r for r in rs if 'error' not in r]
            s = summ(rs); s['errors'] = len(err); s['wait_rate'] = round(sum(r['n_wait'] for r in rs) / max(1, sum(r['n_gz'] for r in rs)), 4)
            s['per_ep'] = [[r['seed'], r['src'], r['out'], r['ret']] for r in rs]
            out['order'][name] = s
            print(name, json.dumps({k2: v for k2, v in s.items() if k2 != 'per_ep'}), f'{time.time() - t0:.0f}s', flush=True)
    R = {k: v['ret'] for k, v in out['order'].items()}
    order_ok = R['expert'] > R['r2'] > R['r2_explore'] > R['random'] > R['still']
    if not order_ok:
        fails.append(f'reward order {R}')
    out['checks'] = dict(order_ok=order_ok, returns=R, fails=fails, passed=not fails)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open('logs/sanity_rl2.json', 'w', encoding='utf-8'), ensure_ascii=False)
    print('CHECKS', json.dumps(out['checks'], ensure_ascii=False), flush=True)
    sys.exit(0 if not fails else 1)
