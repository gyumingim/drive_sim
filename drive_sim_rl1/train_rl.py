"""rl1 PPO fine-tune (python 3.13 main + CPU rollout pool; PPO updates in the CUDA server rl_gpu.py).
python train_rl.py --seed K [--iters 40 --eps 48 --procs 12]
Episode seeds 93,000,000 + 1,000,000 K + it*eps + j (fresh; training-range layouts only), scenario mix rl.MIX.
Iterations 1-3: critic only (actor frozen) so the first advantages are not noise. Mini-eval (deterministic mean policy) on the first 96
seeds of the sanity set (95,000,000+) every 10 iterations + at the end. Resumable: per-iteration checkpoint data/rl_sK.ckpt (head, optimizer, RNG)
+ logs/rl_sK_log.jsonl; output data/rl_sK.pt (= student_r2.pt + rl_state, eval-compatible)."""
import argparse, json, os, subprocess, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import rl, rl_head

PY312 = r'C:/Users/a3162/AppData/Local/Programs/Python/Python312/python.exe'
BASE = 'data/student_r2.pt'


def mini_jobs(hs, n=96):
    return [(rl.src_of(95_000_000 + i), 95_000_000 + i, 'det', hs, False, False, 0) for i in range(n)]


def summ(rs):
    o = [r['out'] for r in rs]; n = len(rs)
    return dict(n=n, ok=o.count('ok'), fault=o.count('fault'), unavoid=o.count('unavoid'), timeout=o.count('timeout'), red=o.count('red'), off=o.count('off'),
                ret=round(float(np.mean([r['ret'] for r in rs])), 4), still=round(float(np.mean([r['still_frac'] for r in rs])), 3),
                speed=round(float(np.mean([r['avg_speed'] for r in rs])), 3),
                uns=dict(n=sum(r['src'].startswith('uns') for r in rs), ok=sum(r['src'].startswith('uns') and r['out'] == 'ok' for r in rs),
                         fault=sum(r['src'].startswith('uns') and r['out'] == 'fault' for r in rs)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--eps', type=int, default=48); ap.add_argument('--procs', type=int, default=12); ap.add_argument('--critic_warm', type=int, default=3)
    a = ap.parse_args(); K = a.seed
    tag = f'rl_s{K}'; ck = f'data/{tag}.ckpt'; hp = f'data/{tag}_head.pt'; lg = f'logs/{tag}_log.jsonl'
    os.makedirs('data/rl_tmp', exist_ok=True)
    srv = subprocess.Popen([PY312, 'rl_gpu.py'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=dict(os.environ, PYTHONIOENCODING='utf-8'))

    def call(d):
        srv.stdin.write(json.dumps(d) + '\n'); srv.stdin.flush(); r = json.loads(srv.stdout.readline())
        if not r.get('ok'):
            print('SERVER ERROR', r, flush=True); sys.exit(4)
        return r

    st = call(dict(cmd='init', ckpt=ck, seed=K, head_out=hp)); it0 = st['it']
    hs = torch.load(hp, map_location='cpu')
    log = lambda d: open(lg, 'a', encoding='utf-8').write(json.dumps(d) + '\n')
    if it0 == 0:
        log(dict(kind='start', created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), inputs=dict(base=BASE, mix=rl.MIX, seed0=93_000_000 + 1_000_000 * K,
                 reward=dict(prog=rl.R_PROG, stop=rl.R_STOP, ok=rl.R_OK, fault=rl.R_FAULT, unavoid=rl.R_UNAV, off=rl.R_OFF, timeout=rl.R_TO, jerk=rl.R_JERK),
                 dec=rl.DEC, sig0=rl_head.SIG0, umax=rl_head.UMAX)))
    else:
        log(dict(kind='resume', at=time.strftime('%Y-%m-%d %H:%M:%S'), from_it=it0))
    print(f'{tag} start at it {it0}', flush=True)
    with Pool(a.procs, initializer=rl._init, initargs=(BASE,)) as pool:
        for it in range(it0 + 1, a.iters + 1):
            t0 = time.time()
            seeds = [93_000_000 + 1_000_000 * K + (it - 1) * a.eps + j for j in range(a.eps)]
            jobs = [(rl.src_of(s), s, 'sample', hs, True, False, s * 7 + K) for s in seeds]
            res = pool.map(rl.job, jobs, chunksize=1)
            bad = [r for r in res if 'error' in r]
            if bad:
                log(dict(kind='episode_errors', it=it, errors=bad[:3])); print('episode errors', bad[:2], flush=True)
            res = [r for r in res if 'error' not in r and r['n_dec'] > 0]
            T = [r['traj'] for r in res]
            B = dict(x=np.concatenate([t['x'] for t in T]), tf=np.concatenate([t['tf'] for t in T]), u=np.concatenate([t['u'] for t in T]),
                     lp=np.concatenate([t['lp'] for t in T]), r=np.concatenate([t['r'] for t in T]),
                     ep=np.concatenate([np.full(len(t['u']), i, np.int32) for i, t in enumerate(T)]))
            bp = f'data/rl_tmp/{tag}_batch.npz'; np.savez(bp, **B)
            tr = summ(res); tr_by = {}
            for r in res:
                tr_by.setdefault(r['src'], []).append(r['out'])
            up = call(dict(cmd='update', batch=bp, head_out=hp, ckpt=ck, it=it, actor_on=int(it > a.critic_warm)))
            hs = torch.load(hp, map_location='cpu')
            row = dict(kind='iter', it=it, t=time.strftime('%H:%M:%S'), sec=round(time.time() - t0, 1), train=tr,
                       train_by_src={k: dict(n=len(v), ok=v.count('ok'), fault=v.count('fault'), timeout=v.count('timeout')) for k, v in tr_by.items()},
                       u_mean=round(float(B['u'].mean()), 4), upd=up)
            if it % 10 == 0 or it == a.iters:
                mr = pool.map(rl.job, mini_jobs(hs), chunksize=1)
                row['mini'] = summ([r for r in mr if 'error' not in r])
            log(row)
            print(json.dumps(dict(it=it, sec=row['sec'], ok=tr['ok'], to=tr['timeout'], fault=tr['fault'], unav=tr['unavoid'], ret=tr['ret'], still=tr['still'],
                                  mu=up['mu_mean'], std=up['std'], ev=up['expl_var'], akl=up['approx_kl'], mini=row.get('mini'))), flush=True)
    call(dict(cmd='quit'))
    c = torch.load(BASE, map_location='cpu', weights_only=False)
    c['rl_state'] = hs; c['rl_info'] = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seed=K, iters=a.iters, eps=a.eps, base=BASE, mix=rl.MIX)
    torch.save(c, f'data/{tag}.pt.tmp'); os.replace(f'data/{tag}.pt.tmp', f'data/{tag}.pt')
    print('DONE RL', tag, flush=True)
