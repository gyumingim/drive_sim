"""rl1 SANITY 3 (no collapse): RL seed K's mini-evals (96 sanity seeds, deterministic) vs r2 on the same 96 seeds (from logs/sanity_rl.json).
Pass: every mini-eval ok >= r2 ok - 5, timeout <= r2 + 5, at-fault <= r2 + 3. python check_short.py K -> logs/short_check_sK.json, exit 1 on fail."""
import json, sys, time
K = int(sys.argv[1])
san = json.load(open('logs/sanity_rl.json', encoding='utf-8'))
r2 = {s: o for s, o, _ in san['drivers']['r2']['per_ep']}
seeds = [95_000_000 + i for i in range(96)]
ref = dict(ok=sum(r2[s] == 'ok' for s in seeds), timeout=sum(r2[s] == 'timeout' for s in seeds), fault=sum(r2[s] == 'fault' for s in seeds),
           ret=None)
rows = [json.loads(l) for l in open(f'logs/rl_s{K}_log.jsonl', encoding='utf-8')]
mini = [(r['it'], r['mini']) for r in rows if r.get('kind') == 'iter' and 'mini' in r]
fails = [dict(it=i, **m) for i, m in mini if m['ok'] < ref['ok'] - 5 or m['timeout'] > ref['timeout'] + 5 or m['fault'] > ref['fault'] + 3]
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['logs/sanity_rl.json', f'logs/rl_s{K}_log.jsonl'], r2_mini=ref,
           mini=[dict(it=i, **{k: m[k] for k in ('ok', 'fault', 'unavoid', 'timeout', 'red', 'off', 'ret', 'still', 'speed')}) for i, m in mini], fails=fails, passed=not fails)
json.dump(out, open(f'logs/short_check_s{K}.json', 'w'), indent=1)
print(json.dumps(out)); sys.exit(0 if not fails else 1)
