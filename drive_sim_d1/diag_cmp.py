"""diagnostic: diag_long_s0 (32k steps) vs s12 / expert / r1_s0..2 on the SAME 20 % EVAL-R1 subset (first ceil(0.2 n) seeds of each slice). -> logs/diag_cmp.md"""
import json, math, time
import evalr1
D = json.load(open('data/eval_s/diag_long_s0_evalr1smoke.json', encoding='utf-8'))
names = ['s12', 'expert', 'r1_s0', 'r1_s1', 'r1_s2']
E = {n: json.load(open(f'data/eval_s/{n}_evalr1.json', encoding='utf-8')) for n in names}
sub = {sl: {r['seed'] for r in v['per_seed']} for sl, v in D['sets'].items()}
def fam_stats(J, restrict):
    out = {}
    for sl, v in J['sets'].items():
        f = v['family']; rows = [r for r in v['per_seed'] if r['seed'] in sub[sl]] if restrict else v['per_seed']
        o = out.setdefault(f, dict(n=0, ok=0, fault=0, red=0))
        o['n'] += len(rows); o['ok'] += sum(r['out'] == 'ok' for r in rows); o['fault'] += sum(r['out'] == 'fault' for r in rows); o['red'] += sum(r['out'] == 'red' for r in rows)
    return out
S = {n: fam_stats(E[n], True) for n in names}; S['diag_long_s0'] = fam_stats(D, False)
cols = names + ['diag_long_s0']
L = [f'# 진단: 32,000 스텝 (seed 0) vs 8,000 스텝 r1 / s12 / 선생님 — EVAL-R1 앞 20 % (같은 시드, {sum(S["s12"][f]["n"] for f in S["s12"])} 판) ({time.strftime("%Y-%m-%d %H:%M")})', '',
     '성공 % (과실, 정지 위반 red)', '', '| 계열 | 판 | ' + ' | '.join(cols) + ' |', '|---' * (2 + len(cols)) + '|']
for f in evalr1.FAMILY_ORDER:
    L.append(f'| {f} | {S["s12"][f]["n"]} | ' + ' | '.join(f'{100 * S[c][f]["ok"] / S[c][f]["n"]:.1f} ({S[c][f]["fault"]}, {S[c][f]["red"]})' for c in cols) + ' |')
L.append('| 평균 성공 | | ' + ' | '.join(f'{sum(100 * S[c][f]["ok"] / S[c][f]["n"] for f in evalr1.FAMILY_ORDER) / 8:.1f}' for c in cols) + ' |')
L.append('| 과실 합 | | ' + ' | '.join(str(sum(S[c][f]['fault'] for f in evalr1.FAMILY_ORDER)) for c in cols) + ' |')
open('logs/diag_cmp.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
