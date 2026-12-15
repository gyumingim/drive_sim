import json, sys, numpy as np
res = json.load(open(sys.argv[1])); modes = sys.argv[2].split(','); held = sys.argv[3] == '1'; nshow = int(sys.argv[4])
ex = {(r['seed']): r for r in res if r['mode'] == 'expert'}
for m in modes:
    for r in [r for r in res if r['mode'] == m and r['held'] == held][:nshow]:
        z = eval(r['zone']) if isinstance(r['zone'], str) else r['zone']
        tr = r['tr']; b0 = z['s0'] + 1
        print(f"\n{m} seed {r['seed']} ok {r['ok']} hit {r['hit']} steps {r['steps']} params {r['params']} zone b0={b0:.1f} line={z['line']:.1f} s1={z['s1']:.1f}")
        print('  cols: s_nom, lat_vs_nominal, lat_vs_bypass, v, route, nobj, pred_y@2s, expert_y@2s, pred_len, exp_len')
        # print every ~4 m from b0-30 to end
        last = -1e9
        for t in tr:
            if t[0] >= b0 - 34 and (t[0] - last >= 4 or t is tr[-1]):
                print('   ', t[:10]); last = t[0]
