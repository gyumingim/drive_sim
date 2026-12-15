"""'stopped & expert says go' counts per family: |v|<0.3 m/s and last label waypoint > 5 m. python diag/stopgo.py OUT.json file1 file2 ...
(paths relative to the scratchpad root)."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.getcwd()); import scen
out = {}; R = os.path.dirname(os.getcwd())
for f in sys.argv[2:]:
    try:
        z = np.load(os.path.join(R, f), allow_pickle=True); src = z['src']; v = z['ego'][:, 3]; L = np.linalg.norm(z['wps'][:, -1], axis=-1)
    except Exception as e:
        out.setdefault('_skipped', []).append([f, repr(e)[:80]]); continue
    sg = (np.abs(v) < 0.3) & (L > 5)
    for k in np.unique(src):
        fam = 'map' if k < 0 else scen.FAMILIES[int(k)]; m = src == k
        o = out.setdefault(fam, dict(n=0, stopped=0, stop_go=0)); o['n'] += int(m.sum()); o['stopped'] += int((m & (np.abs(v) < 0.3)).sum()); o['stop_go'] += int((m & sg).sum())
    print(f, flush=True)
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), files=sys.argv[2:], counts=out), open(sys.argv[1], 'w'), indent=1)
