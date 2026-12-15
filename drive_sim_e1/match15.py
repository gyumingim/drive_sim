"""cyc15: tune --src_mult of arm H on DRY runs only so its expected family loss shares match arm F's (logs/c15f_s0_dry.txt, F src_mult).
python match14.py ARM [iters]  -> logs/match14_ARM.json (all iterations) ; prints the chosen SRC_MULT. No training result is used."""
import json, os, re, subprocess, sys, time
ARM = sys.argv[1]; IT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
FAM = ['map', 'rot', 'uns', 'obs', 'clo', 'aly', 'sch']
def shares(f):
    t = open(f, encoding='utf-8').read()
    m2 = re.search(r'stop-line subset shares %[^{]*(\{.*\})', t)   # missing when the dry run aborts on --max_share (shares are printed before the abort)
    return json.loads(re.search(r'expected loss share % (\{.*\})', t).group(1)), (json.loads(m2.group(1)) if m2 else None)
tgt, tsub = shares('logs/c15f_s0_dry.txt')
mult = {f: 1.0 for f in FAM}
for kv in os.environ['FMULT'].split(','):
    k, v = kv.split('='); mult[k] = float(v)
hist = []
for it in range(IT):
    sm = ','.join(f'{f}={mult[f]:.4f}' for f in FAM if abs(mult[f] - 1) > 1e-9)
    env = dict(os.environ, ARM=ARM, SEED='0', DRY='1', SRC_MULT=sm, DRYTAG=f'_it{it}')
    subprocess.run(['bash', 'run_c15.sh'], env=env, capture_output=True)
    sh, sub = shares(f'logs/c15{ARM.lower()}_s0_dry_it{it}.txt')
    err = max(abs(sh[f] - tgt[f]) for f in FAM)
    hist.append(dict(it=it, src_mult=sm, shares=sh, max_abs_err=err, subset=sub)); print(it, sm, sh, 'maxerr', err, flush=True)
    if err <= 0.15 and sub is not None:
        break
    for f in FAM:   # multiplicative update, map fixed at 1 (scale-free shares; cap x6 makes it slightly nonlinear)
        mult[f] *= (tgt[f] / max(sh[f], 1e-3))
    r = mult['map']; mult = {f: v / r for f, v in mult.items()}
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), arm=ARM, target=tgt, target_subset=tsub, iterations=hist, chosen=hist[-1]['src_mult']), open(f'logs/match15_{ARM}.json', 'w'), indent=1)
print('CHOSEN', hist[-1]['src_mult'])
