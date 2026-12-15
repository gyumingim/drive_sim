"""cyc10 gate wrapper: python gate_c10.py NAME [REF=s2_ref10]  -> runs gate3 rules (unchanged, x9 gate3.py) vs REF (night ref = x8 s2_ref8.json).
Prints the gate3 lines + 'SCEN_PART PASS/FAIL' (6 scenario families only; night sets judged only if present)."""
import subprocess, sys, json, os
n = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else 's2_ref10'
o = subprocess.run([sys.executable, 'gate3.py', 'clo', n, ref, f'data/eval_s/{n}.json', '../drive_sim_x8/data/eval_s/s2_ref8.json'],
                   capture_output=True, text=True, encoding='utf-8')
if o.returncode != 0:
    print(o.stderr); sys.exit(1)
lines = o.stdout.strip().split('\n'); fam = [l for l in lines if l.split(':')[0] in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch')]
print(o.stdout.strip()); print('SCEN_PART', 'FAIL' if any(l.endswith('FAIL') for l in fam) else 'PASS')
