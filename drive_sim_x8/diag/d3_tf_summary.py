"""Summarise diag/tf_*.json: per maneuver phase and model -> ADE, |steer err|, |accel err|, direction (gear) agreement.
python diag/d3_tf_summary.py diag/tf_X.json"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); names = [x.split('=')[0] for x in d['spec'].split(',')]
PH = ['approach', 'stop_wait', 'reverse', 'cusp', 'fwd_arc', 'exit_join', 'post_turn']
rows = [r for e in d['res'] for r in e['rows']]
print(f"seeds {len(d['res'])}, steps {len(rows)}; nav non-zero in man steps: {np.mean([r['nav_nz'] for r in rows if r['ph'] in ('reverse','cusp','fwd_arc','exit_join')]):.3f}")
print('| phase | n | expert reverse % | ' + ' | '.join(f'{n} ADE / steer / accel / dir-agree %' for n in names) + ' |')
print('|' + '---|' * (3 + len(names)))
for ph in PH:
    rr = [r for r in rows if r['ph'] == ph]
    if not rr:
        continue
    mv = [r for r in rr if r['pe'] >= 0.3]
    cells = []
    for n in names:
        ade = np.mean([r[n][0] for r in rr]); st = np.mean([abs(r[n][1] - r['se']) for r in rr]); ac = np.mean([abs(r[n][2] - r['ae']) for r in rr])
        da = 100 * np.mean([r[n][3] == r['de'] for r in mv]) if mv else float('nan')
        cells.append(f'{ade:.2f} / {st:.3f} / {ac:.2f} / {da:.0f}')
    print(f"| {ph} | {len(rr)} | {100 * np.mean([r['de'] < 0 for r in mv]) if mv else float('nan'):.0f} | " + ' | '.join(cells) + ' |')
# reverse-specific: when the expert wants reverse (moving label), share where the student also outputs reverse
print('\nexpert label = reverse & moving: student reverse share; expert = forward & moving: student forward share')
for n in names:
    rv = [r for r in rows if r['pe'] >= 0.3 and r['de'] < 0]; fw = [r for r in rows if r['pe'] >= 0.3 and r['de'] > 0 and r['ph'] in ('fwd_arc', 'exit_join')]
    print(f"{n}: reverse {100 * np.mean([r[n][3] < 0 for r in rv]):.1f}% of {len(rv)}, man-forward {100 * np.mean([r[n][3] > 0 for r in fw]):.1f}% of {len(fw)}")
