"""r2 EVAL-R1 queue worker: python evalq_r2.py W (2 workers). Tasks r2_s3, r2_s4, r2_s5 (each once logs/run_r2_sK.txt says DONE); s12/expert/r1b jsons reused (skipped: exist).
mkdir lock per task; exit code checked and logged; a failed eval is written to logs/evalfail_<name>.txt (never marked done)."""
import os, subprocess, sys, time, glob
W = sys.argv[1]
env = dict(os.environ, PYTHONIOENCODING='utf-8')
TASKS = [('s12', 'data/student_s12.pt'), ('expert', ''), ('r2_s3', 'data/r2_s3.pt'), ('r2_s4', 'data/r2_s4.pt'), ('r2_s5', 'data/r2_s5.pt')]
HARD = os.environ.get('HARD_DEADLINE', '23:59')


def log(m):
    open(f'logs/evalq_r2_w{W}.txt', 'a', encoding='utf-8').write(f'[{time.strftime("%H:%M:%S")}] {m}\n')


def state(n):
    if n in ('s12', 'expert'):
        return 'ready'
    t = f'logs/run_{n}.txt'
    if not os.path.exists(t):
        return 'wait'
    s = open(t).read()
    return 'ready' if f'DONE {n}' in s else ('failed' if 'FAILED' in s else 'wait')


def ntrain():
    r = 0
    for t in glob.glob('logs/run_r2_s*.txt'):
        s = open(t).read()
        if 'START' in s and 'DONE' not in s and 'FAILED' not in s:
            r += 1
    return r


while True:
    if time.strftime('%H:%M') >= HARD:
        log('hard deadline'); break
    pend = did = False
    for n, ck in TASKS:
        out = f'data/eval_s/{n}_evalr1.json'
        if os.path.exists(out) or os.path.exists(f'logs/lock_{n}'):
            continue
        st = state(n)
        if st == 'failed':
            continue
        pend = True
        if st != 'ready':
            continue
        os.mkdir(f'logs/lock_{n}')
        P = int(os.environ.get('EVAL_PROCS', '6'))   # training now runs on the GPU (1 CPU core)
        log(f'eval {n} procs {P} (training procs {ntrain()})')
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
