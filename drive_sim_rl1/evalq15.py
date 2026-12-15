"""cyc15 eval queue worker: python evalq15.py W  (run 2 workers). Takes the first task (priority order) whose checkpoint exists and is not locked
(mkdir lock logs/lock_<task>), runs it with procs from procs14.sh nfree. Gate decision (gate15.py) runs once all gate tasks are done.
Optional tasks (F1-F3 finals) are skipped when they would start after OPT_DEADLINE. Writes logs/evalq15_wW.txt."""
import os, subprocess, sys, time
W = sys.argv[1]
OPT_DEADLINE = os.environ.get('OPT_DEADLINE', '07:35')
HARD_DEADLINE = os.environ.get('HARD_DEADLINE', '08:05')
env = dict(os.environ, PYTHONIOENCODING='utf-8')
CK = {'s10': 'data/student_s10.pt', 's11': 'data/student_s11.pt', 'expert': '', 'c14f_s1': 'data/c14f_s1.pt', 'c14f_s2': 'data/c14f_s2.pt',
      'c15f_s3': 'data/c15f_s3.pt', **{f'c15h_s{i}': f'data/c15h_s{i}.pt' for i in range(5)}}
GATE = ['s10', 's11', 'c14f_s1', 'c14f_s2', 'c15h_s0', 'c15h_s1', 'c15h_s2', 'c15f_s3', 'c15h_s3', 'c15h_s4']
TASKS = [('gate', n, False) for n in GATE[:2]] + [('final', 's11', False)] + [('gate', n, False) for n in GATE[2:]] + \
        [('final', f'c15h_s{i}', False) for i in range(5)] + [('gen', 'ADOPTED', False), ('final', 's10', False), ('final', 'expert', False)] + \
        [('final', n, True) for n in ('c14f_s1', 'c14f_s2', 'c15f_s3')]


def now():
    return time.strftime('%H:%M')


def log(m):
    open(f'logs/evalq15_w{W}.txt', 'a', encoding='utf-8').write(f'[{time.strftime("%H:%M:%S")}] {m}\n')


def trained(n):
    if n in ('s10', 's11', 'expert', 'c14f_s1', 'c14f_s2'):
        return True
    t = f"logs/run_{n}.txt"
    return os.path.exists(t) and ('DONE c15' in open(t).read())


def failed(n):
    t = f"logs/run_{n}.txt"
    return os.path.exists(t) and 'FAILED' in open(t).read()


def nfree():
    p = subprocess.run(['bash', '-c', f'source procs14.sh; nfree q{W}'], capture_output=True, text=True).stdout.strip()
    return int(p or 3)


def out_file(k, n):
    return f'data/eval_s/{n}_{k}.json' if k != 'gen' else 'data/eval_s/ADOPTED_gen.done'


def gates_done():
    return all(os.path.exists(f'data/eval_s/{n}_gate.json') or failed(n) for n in GATE)


while True:
    if now() >= HARD_DEADLINE:
        log('hard deadline, stop'); break
    if gates_done() and not os.path.exists('data/eval_s/gate15.json') and not os.path.exists('logs/lock_gate15'):
        os.mkdir('logs/lock_gate15'); log('gate decision')
        subprocess.run(f'python gate15.py > logs/gate15_out.txt 2>&1', shell=True, env=env); log(open('logs/gate15_out.txt', encoding='utf-8').read()[-400:])
    pend = False; did = False
    for k, n, opt in TASKS:
        if os.path.exists(out_file(k, n)) or os.path.exists(f'logs/lock_{k}_{n}'):
            continue
        if failed(n):
            continue
        if opt and now() >= OPT_DEADLINE:
            continue
        pend = True
        if k == 'gen':
            if not os.path.exists('data/eval_s/gate15.json'):
                continue
            import json
            g = json.load(open('data/eval_s/gate15.json', encoding='utf-8'))
            os.mkdir(f'logs/lock_{k}_{n}')
            if g.get('adopt'):
                a = g['adopt']; P = nfree(); log(f'gen11 {a} procs {P}')
                subprocess.run(f'MODELS="{a}=data/{a}.pt" PROCS={P} bash gen_eval11.sh > logs/gen11_q.txt 2>&1', shell=True, env=env)
            open(out_file(k, n), 'w').write(time.strftime('%H:%M:%S')); did = True; log('gen done'); break
        if not trained(n):
            continue
        os.mkdir(f'logs/lock_{k}_{n}')
        P = nfree(); log(f'{k} {n} procs {P}')
        r = subprocess.run(f'python eval15.py --student "{CK[n]}" --name {n} --set {k} --procs {P} > logs/eval_{n}_{k}.txt 2>&1', shell=True, env=env)
        log(f'{k} {n} exit {r.returncode}: ' + open(f'logs/eval_{n}_{k}.txt', encoding='utf-8').read()[-300:].replace('\n', ' '))
        did = True; break
    if not pend:
        log('queue empty'); break
    if not did:
        time.sleep(30)
subprocess.run(['bash', '-c', f'echo 0 > logs/procs_q{W}.txt'])
log('WORKER DONE')
