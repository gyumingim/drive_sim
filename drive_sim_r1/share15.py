"""cyc15: append the pre-training share table (F target dry run vs H matched dry run) to decisions.md. Dry runs only (no training result)."""
import json, re, time
def shares(f):
    t = open(f, encoding='utf-8').read()
    return json.loads(re.search(r'expected loss share % (\{.*\})', t).group(1)), json.loads(re.search(r'stop-line subset shares %[^{]*(\{.*\})', t).group(1)), re.search(r'samples train (\d+)', t).group(1)
m = json.load(open('logs/match15_H.json'))
it = m['iterations'][-1]['it']
rows = [('F (target, c14 F src_mult)', 'logs/c15f_s0_dry_target.txt'), (f'H (src_mult {m["chosen"]})', f'logs/c15h_s0_dry_it{it}.txt')]
FAM = ['map', 'rot', 'uns', 'obs', 'clo', 'aly', 'sch', 'turn-around (man)']
SUB = ['overshoot_corr_clo', 'overshoot_corr_uns+clo', 'creep_label_uns+clo', 'hold_label_uns+clo', 'stop_done_go']
T = [f'\n## {time.strftime("%Y-%m-%d %H:%M")} — share table (dry runs, BEFORE any H training; F3 training already started with the unchanged cyc14 F recipe)',
     '| arm | train samples | ' + ' | '.join(FAM) + ' | ' + ' | '.join(f'{s} draw/loss (n)' for s in SUB) + ' | h15_a+h15_b draw/loss | c11_d0 draw |', '|' + '---|' * (3 + len(FAM) + len(SUB))]
for name, f in rows:
    sh, sub, n = shares(f)
    bf = sub['by_file']; h = [bf.get(k, {'draw': 0, 'loss': 0}) for k in ('h15_a.npz', 'h15_b.npz')]
    T.append(f'| {name} | {n} | ' + ' | '.join(str(sh[k]) for k in FAM) + ' | ' + ' | '.join(f"{sub[s]['draw']} / {sub[s]['loss']} ({sub[s]['n']})" for s in SUB)
             + f" | {round(h[0]['draw'] + h[1]['draw'], 3)} / {round(h[0]['loss'] + h[1]['loss'], 3)} | {bf['c11_d0.npz']['draw']} |")
T.append(f'- matching: {len(m["iterations"])} dry iterations, max family error {m["iterations"][-1]["max_abs_err"]} pp (logs/match15_H.json).')
open('decisions.md', 'a', encoding='utf-8').write('\n'.join(T) + '\n'); print('\n'.join(T))
