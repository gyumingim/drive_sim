"""rl2 collapse check (decisions.md 6): RL seed K's mini-evals (120 seeds 260,400,000.., deterministic, MIX2) vs r2 on the same seeds.
r2 reference computed once -> logs/mini_r2.json. Pass: every mini-eval ok >= r2 ok - 6, timeout <= r2 + 6, at-fault <= r2 + 3.
python check_short.py K -> logs/short_check_sK.json, exit 1 on fail."""
import json, os, sys, time
from multiprocessing import Pool
import rl
from train_rl import mini_jobs, summ

if __name__ == '__main__':
    K = int(sys.argv[1])
    if not os.path.exists('logs/mini_r2.json'):
        with Pool(12, initializer=rl._init, initargs=('data/student_r2.pt',)) as p:
            rs = p.map(rl.job, [(s, sd, 'r2', None, False, False, 0) for s, sd, *_ in mini_jobs(None)], chunksize=1)
        json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs='r2 (data/student_r2.pt) on mini seeds 260400000..+119, mode r2', summ=summ(rs),
                       per_ep=[[r['seed'], r['src'], r['out']] for r in rs]), open('logs/mini_r2.json', 'w'))
    ref = json.load(open('logs/mini_r2.json'))['summ']
    rows = [json.loads(l) for l in open(f'logs/rl_s{K}_log.jsonl', encoding='utf-8')]
    mini = [(r['it'], r['mini']) for r in rows if r.get('kind') == 'iter' and 'mini' in r]
    fails = [dict(it=i, **{k: m[k] for k in ('ok', 'fault', 'timeout')}) for i, m in mini if m['ok'] < ref['ok'] - 6 or m['timeout'] > ref['timeout'] + 6 or m['fault'] > ref['fault'] + 3]
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['logs/mini_r2.json', f'logs/rl_s{K}_log.jsonl'], r2_mini={k: ref[k] for k in ('ok', 'fault', 'timeout', 'red', 'ret')},
               mini=[dict(it=i, **{k: m[k] for k in ('ok', 'fault', 'unavoid', 'timeout', 'red', 'off', 'ret', 'still', 'speed', 'wait_rate')}) for i, m in mini], fails=fails, passed=not fails)
    json.dump(out, open(f'logs/short_check_s{K}.json', 'w'), indent=1)
    print(json.dumps(out)); sys.exit(0 if not fails else 1)
