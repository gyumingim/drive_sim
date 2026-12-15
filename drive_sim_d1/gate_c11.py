"""cyc11 gate wrapper: python gate_c11.py NAME [REF=s9_ref11]  -> gate3 rules (unchanged, x9 gate3.py, target clo) vs REF.
Night reference = x10 c10c_s1.json (= s9 checkpoint, night code path unchanged since x10; reused, decisions.md 17:27).
Prints the gate3 lines + 'SCEN_PART PASS/FAIL' (6 scenario families only; night sets judged only if present)."""
import subprocess, sys
n = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else 's9_ref11'
o = subprocess.run([sys.executable, 'gate3.py', 'clo', n, ref, f'data/eval_s/{n}.json', '../drive_sim_x10/data/eval_s/c10c_s1.json'],
                   capture_output=True, text=True, encoding='utf-8')
if o.returncode != 0:
    print(o.stderr); sys.exit(1)
lines = o.stdout.strip().split('\n'); fam = [l for l in lines if l.split(':')[0] in ('rot', 'uns', 'obs', 'clo', 'aly', 'sch')]
print(o.stdout.strip()); print('SCEN_PART', 'FAIL' if any(l.endswith('FAIL') for l in fam) else 'PASS')
