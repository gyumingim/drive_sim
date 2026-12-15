"""d1 eval queue worker: python evalq_d1.py W. Tasks = (suite, name): EVAL-R2 (e1 evalset.py) + EVAL-NPC (d1evalnpc.py) for every d1 model
once logs/run_<name>.txt says DONE; EVAL-NPC also for r2_s3/4/5 + expert (their EVAL-R2 jsons are copied from e1). mkdir lock, exit code checked,
failures -> logs/evalfail_<name>_<suite>.txt (never marked done). FINAL-LOCK is never run."""
import os, subprocess, sys, time
W = sys.argv[1]; P = os.environ.get('EVAL_PROCS', '6')
env = dict(os.environ, PYTHONIOENCODING='utf-8')
ARMS = dict(base=(10, 11, 12), p=(13, 14, 15), mc=(16, 17, 18), all=(19, 20, 21))
MODELS = [(f'd1_{a}_s{s}', f'data/d1_{a}_s{s}.pt') for a, ss in ARMS.items() for s in ss]
R2 = [('r2_s3', '../drive_sim_r2/data/r2_s3.pt'), ('r2_s4', '../drive_sim_r2/data/r2_s4.pt'), ('r2_s5', '../drive_sim_r2/data/r2_s5.pt'), ('expert', '')]
TASKS = [(s, n, c) for n, c in R2 for s in ('npc',)] + [(s, n, c) for n, c in MODELS for s in ('evalr2', 'npc')]
SKIP = set(os.environ.get('SKIP_ARMS', '').split(',')) - {''}


def log(m):
    open(f'logs/evalq_d1_w{W}.txt', 'a', encoding='utf-8').write(f'[{time.strftime("%H:%M:%S")}] {m}\n')


def state(n):
    if not n.startswith('d1_'):
        return 'ready'
    if n.split('_')[1] in SKIP:
        return 'skip'
    t = f'logs/run_{n}.txt'
    if not os.path.exists(t):
        return 'wait'
    s = open(t).read()
    return 'ready' if f'DONE {n}' in s else ('failed' if 'FAILED' in s else 'wait')


while True:
    pend = did = False
    for suite, n, ck in TASKS:
        out = f'data/eval_s/{n}_{suite}.json'
        if os.path.exists(out) or os.path.exists(f'logs/lock_{n}_{suite}'):
            continue
        st = state(n)
        if st in ('failed', 'skip'):
            continue
        pend = True
        if st != 'ready':
            continue
        os.mkdir(f'logs/lock_{n}_{suite}')
        cmd = ['python', 'evalset.py', '--suite', 'evalr2', '--student', ck, '--name', n, '--procs', P] if suite == 'evalr2' else \
              ['python', 'd1evalnpc.py', '--student', ck, '--name', n, '--procs', P]
        log(f'start {suite} {n}')
        r = subprocess.run(cmd, stdout=open(f'logs/eval_{n}_{suite}.txt', 'w'), stderr=subprocess.STDOUT, env=env)
        ok = r.returncode == 0 and os.path.exists(out)
        log(f'{suite} {n} exit {r.returncode} ok {ok}')
        if not ok:
            open(f'logs/evalfail_{n}_{suite}.txt', 'w').write(f'exit {r.returncode}\n')
        did = True; break
    if not pend:
        log('queue empty'); break
    if not did:
        time.sleep(30)
log('WORKER DONE')
