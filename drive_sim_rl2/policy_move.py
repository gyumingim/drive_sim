"""rl2: how far each RL policy moved from r2 (from logs/rl_sK_log.jsonl, PPO update stats on each iteration's own batch).
-> logs/policy_move.json + logs/policy_move.md"""
import json, os, time
import numpy as np
K = ['mu_abs', 'mu_mean', 'std', 'p_wait_zone', 'det_wait_zone', 'kl_ref', 'kl_gate', 'approx_kl', 'expl_var']
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=[f'logs/rl_s{k}_log.jsonl' for k in range(3)], seeds={})
md = ['# rl2 policy movement from r2 (start: |mu| 0, std 0.25, p_wait 0.047, det gate never)', '',
      '| seed | |mu| last10 | std | p_wait (zone, sampled) | det gate fires (zone states) | KL u | KL gate | train wait rate | mini ok (it 30..200) |', '|' + '---|' * 9]
for k in range(3):
    if not os.path.exists(f'logs/rl_s{k}_log.jsonl'):
        continue
    rows = [json.loads(l) for l in open(f'logs/rl_s{k}_log.jsonl', encoding='utf-8')]
    it = [r for r in rows if r.get('kind') == 'iter']
    if not it:
        continue
    last = it[-10:]
    s = {key: round(float(np.mean([r['upd'][key] for r in last])), 5) for key in K}
    s['train_wait_rate'] = round(float(np.mean([r['train']['wait_rate'] for r in last])), 4)
    s['max_det_wait_zone_any_iter'] = max(r['upd']['det_wait_zone'] for r in it)
    s['max_mu_abs_any_iter'] = max(r['upd']['mu_abs'] for r in it)
    s['iters'] = len(it); s['mini_ok'] = [r['mini']['ok'] for r in it if 'mini' in r]
    out['seeds'][f'rl_s{k}'] = s
    md.append(f"| rl_s{k} | {s['mu_abs']:.3f} m/s | {s['std']:.3f} | {s['p_wait_zone']:.3f} | {100 * s['det_wait_zone']:.2f} % (max {100 * s['max_det_wait_zone_any_iter']:.2f} %) | "
              f"{s['kl_ref']:.4f} | {s['kl_gate']:.4f} | {s['train_wait_rate']:.3f} | {s['mini_ok']} |")
json.dump(out, open('logs/policy_move.json', 'w'), indent=1)
open('logs/policy_move.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))
