"""rl1 EVAL-R1 queue worker: python evalq_rl1.py W. Tasks rl_s0..2, ctl_s0..2 (ready when logs/done_<name> exists). mkdir lock per task;
exit code checked and logged; failed eval -> logs/evalfail_<name>.txt (never marked done). Procs from env EVAL_PROCS."""
import os, subprocess, sys, time
W = sys.argv[1]
env = dict(os.environ, PYTHONIOENCODING='utf-8')
TASKS = [(f'{a}_s{k}', f'data/{a}_s{k}.pt') for k in range(3) for a in ('rl', 'ctl')]


def log(m):
    open(f'logs/evalq_rl1_w{W}.txt', 'a', encoding='utf-8').write(f'[{time.strftime("%H:%M:%S")}] {m}\n')


while True:
    pend = did = False
    for n, ck in TASKS:
        out = f'data/eval_s/{n}_evalr1.json'
        if os.path.exists(out) or os.path.exists(f'logs/lock_{n}') or os.path.exists(f'logs/evalfail_{n}.txt'):
            continue
        if os.path.exists(f'logs/trainfail_{n}'):
            continue
        pend = True
        if not os.path.exists(f'logs/done_{n}'):
            continue
        os.mkdir(f'logs/lock_{n}')
        P = int(os.environ.get('EVAL_PROCS', '6'))
        log(f'eval {n} procs {P}')
        r = subprocess.run(['python', 'evalr1.py', '--student', ck, '--name', n, '--procs', str(P)], stdout=open(f'logs/eval_{n}.txt', 'w'), stderr=subprocess.STDOUT, env=env)
        ok = r.returncode == 0 and os.path.exists(out)
        log(f'eval {n} exit {r.returncode} ok {ok}: ' + open(f'logs/eval_{n}.txt', encoding='utf-8', errors='replace').read()[-300:].replace('\n', ' '))
        if not ok:
            open(f'logs/evalfail_{n}.txt', 'w').write(f'exit {r.returncode}\n')
        did = True; break
    if not pend:
        log('queue empty'); break
    if not did:
        time.sleep(30)
log('WORKER DONE')
