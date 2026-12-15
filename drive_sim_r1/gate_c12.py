"""cyc12 gate: python gate_c12.py NAME [REF=s10_ref12]
= gate3 rules unchanged (x9 gate3.py) with TARGET uns vs REF (s10 re-run with x12 code on the same gate seeds), plus three extra
conditions written in decisions.md BEFORE any cyc12 gate result:
  (G1) uns at-fault (100 uns gate seeds) <= REF;  (G2) clo turnaround successes >= REF - 3;  (G3) clo post-turn stop violations <= REF + 2
Night reference = x10 c10c_s1 night (as cyc11; the x11 gate also judged against it). Prints SCEN_PART and GATE12 PASS/FAIL."""
import subprocess, sys, json, re
n = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else 's10_ref12'
night = sys.argv[3] if len(sys.argv) > 3 else '../drive_sim_x10/data/eval_s/c10c_s1.json'
o = subprocess.run([sys.executable, 'gate3.py', 'uns', n, ref, f'data/eval_s/{n}.json', night], capture_output=True, text=True, encoding='utf-8')
if o.returncode != 0:
    print(o.stderr); sys.exit(1)
lines = o.stdout.strip().split('\n'); fam = [l for l in lines if l.split(':')[0] in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch')]
print(o.stdout.strip())
E = 'data/eval_s/'
L = lambda f: json.load(open(E + f + '.json', encoding='utf-8'))['sets']
def rows(nm):
    A = L(nm); X = L(nm + '_ext')
    u = A['scen_uns_test']['per_seed'] + A['scen_uns']['per_seed']
    c = A['scen_clo_test']['per_seed'] + X['scen_clo_test']['per_seed']
    return u, c
un, cn = rows(n); ur, cr = rows(ref)
f_n = sum(r['out'] == 'fault' for r in un); f_r = sum(r['out'] == 'fault' for r in ur)
tu = lambda c: [r for r in c if (r['det'] or {}).get('kind') == 'turnaround']
t_n = sum(r['out'] == 'ok' for r in tu(cn)); t_r = sum(r['out'] == 'ok' for r in tu(cr))
v_n = sum(r['out'] == 'red' for r in tu(cn)); v_r = sum(r['out'] == 'red' for r in tu(cr))
g1, g2, g3 = f_n <= f_r, t_n >= t_r - 3, v_n <= v_r + 2
print(f'G1 uns at-fault {f_r}->{f_n} {"" if g1 else "FAIL"}'); print(f'G2 turnaround ok {t_r}->{t_n} {"" if g2 else "FAIL"}'); print(f'G3 post-turn stop-viol {v_r}->{v_n} {"" if g3 else "FAIL"}')
scen_ok = not any(l.endswith('FAIL') for l in fam) and g1 and g2 and g3
print('SCEN_PART', 'PASS' if scen_ok else 'FAIL')
print('GATE12', 'PASS' if (scen_ok and 'GATE PASS' in o.stdout) else 'FAIL')
