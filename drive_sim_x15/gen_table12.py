"""cyc12 generalisation table (inputs still named _gen11 = same gen11 sets): python gen_table11.py MODEL[,..] -> data/eval_s/table_gen12.json + logs/table_gen12.md
seen = tee, skew, double (junction maps of the training map generator, fixed night seeds); unseen = yjunc, five (eval-only road types).
gap = seen success - unseen success (pp). Inputs data/eval_s/<model>_gen11.json."""
import json, sys, time
E = 'data/eval_s/'; SEEN = ['tee', 'skew', 'double']; UNSEEN = ['yjunc', 'five']
T = {}
for m in sys.argv[1].split(','):
    try:
        S = json.load(open(f'{E}{m}_gen11.json', encoding='utf-8'))['sets']
    except FileNotFoundError:
        print('missing', m); continue
    g = lambda ks, k: [S[x]['summary'][k] for x in ks]
    ok = lambda ks: sum(round(S[x]['summary']['success'] * S[x]['summary']['n']) for x in ks)
    n = lambda ks: sum(S[x]['summary']['n'] for x in ks)
    fl = lambda ks: sum(round(S[x]['summary']['coll_fault'] * S[x]['summary']['n']) for x in ks)
    T[m] = dict(seen_ok=ok(SEEN), seen_n=n(SEEN), unseen_ok=ok(UNSEEN), unseen_n=n(UNSEEN), seen_fault=fl(SEEN), unseen_fault=fl(UNSEEN),
                per_set={x: dict(success=S[x]['summary']['success'], fault=round(S[x]['summary']['coll_fault'] * S[x]['summary']['n'])) for x in SEEN + UNSEEN})
    T[m]['gap_pp'] = round(100 * (T[m]['seen_ok'] / T[m]['seen_n'] - T[m]['unseen_ok'] / T[m]['unseen_n']), 1)
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=[f'{E}{m}_gen11.json' for m in T], table=T), open(E + 'table_gen12.json', 'w'), indent=1)
L = ['| model | seen (tee+skew+double) ok/150 (fault) | unseen (yjunc+five) ok/100 (fault) | gap (pp) | tee | skew | double | yjunc | five |', '|' + '---|' * 9]
for m, t in T.items():
    L.append(f"| {m} | {t['seen_ok']} ({t['seen_fault']}) | {t['unseen_ok']} ({t['unseen_fault']}) | {t['gap_pp']} | " + ' | '.join(f"{t['per_set'][x]['success']:.2f}" for x in SEEN + UNSEEN) + ' |')
open('logs/table_gen12.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
