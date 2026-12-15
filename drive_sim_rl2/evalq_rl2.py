"""rl2 eval queue worker: python evalq_rl2.py W. Tasks (in order): INT-2 for r2_s4 / r2_s3 / r2_s5 / expert, then EVAL-R1 + INT-2 for rl_s0..2
and ctl_s0..2 (ready when logs/done_<name> exists). mkdir lock per task; exit code checked and logged; failed eval -> logs/evalfail_<task>.txt.
Procs: file logs/eval_procs_w<W> (re-read before every task; default env EVAL_PROCS or 4). Exits when nothing is pending."""
import os, subprocess, sys, time
W = sys.argv[1]
env = dict(os.environ, PYTHONIOENCODING='utf-8')
BASE = [('r2_s4', 'data/student_r2.pt'), ('r2_s3', '../drive_sim_r2/data/r2_s3.pt'), ('r2_s5', '../drive_sim_r2/data/r2_s5.pt'), ('expert', '')]
TASKS = [(n, ck, 'int2') for n, ck in BASE]
for k in range(3):
    for a in ('rl', 'ctl'):
        TASKS += [(f'{a}_s{k}', f'data/{a}_s{k}.pt', 'evalr1'), (f'{a}_s{k}', f'data/{a}_s{k}.pt', 'int2')]
TASKS.sort(key=lambda t: (t[0].startswith('ctl'), t[2] == 'evalr1') if t[0][:2] in ('rl', 'ct') else (-1, 0))


def log(m):
    open(f'logs/evalq_rl2_w{W}.txt', 'a', encoding='utf-8').write(f'[{time.strftime("%H:%M:%S")}] {m}\n')


def procs():
    try:
        return int(open(f'logs/eval_procs_w{W}').read().strip())
    except Exception:
        return int(os.environ.get('EVAL_PROCS', '4'))


while True:
    pend = did = False
    for n, ck, suite in TASKS:
        t = f'{n}_{suite}'; out = f'data/eval_s/{t}.json'
        if os.path.exists(out) or os.path.exists(f'logs/lock_{t}') or os.path.exists(f'logs/evalfail_{t}.txt') or os.path.exists(f'logs/trainfail_{n}'):
            continue
        pend = True
        if n[:2] in ('rl', 'ct') and not os.path.exists(f'logs/done_{n}'):
            continue
        os.mkdir(f'logs/lock_{t}')
        P = procs(); log(f'{suite} {n} procs {P}')
        script = 'evalr1.py' if suite == 'evalr1' else 'evalint2.py'
        r = subprocess.run(['python', script, '--student', ck, '--name', n, '--procs', str(P)], stdout=open(f'logs/eval_{t}.txt', 'w'), stderr=subprocess.STDOUT, env=env)
        ok = r.returncode == 0 and os.path.exists(out)
        log(f'{suite} {n} exit {r.returncode} ok {ok}: ' + open(f'logs/eval_{t}.txt', encoding='utf-8', errors='replace').read()[-300:].replace('\n', ' '))
        if not ok:
            open(f'logs/evalfail_{t}.txt', 'w').write(f'exit {r.returncode}\n')
        did = True; break
    if not pend:
        log('queue empty'); break
    if not did:
        time.sleep(30)
log('WORKER DONE')
