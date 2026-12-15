"""r1 STEP A: per-file inventory (one file at a time): samples, w>0, per-bucket counts/weights for train episodes (episode % 20 != 0),
plus the s12-recipe emulation inputs. Writes logs/inventory.json."""
import json, sys, time, os
import numpy as np
import r1data
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
out = []
for rel, so, om, in12 in r1data.FILES:
    o, st = r1data.load_file(rel, so, om)
    tr = (o['episode'] % 20) != 0
    fam = np.where(o['src'] < 0, 0, o['src'].astype(int) + 1)
    mult = np.array([1.0] + [r1data.S12_SRC_MULT[f] for f in r1data.FAMS[1:]])[fam]
    w = o['w']; w12 = np.minimum(w * mult, 6.0)
    bk = {}
    for i, b in enumerate(r1data.BUCKETS):
        m = tr & (o['bucket'] == i)
        if m.any():
            bk[b] = dict(n=int(m.sum()), wsum=float(w[m].sum()), w12sum=float(w12[m].sum()), n_aw_ep=int((m & o['aw_ep']).sum()))
    st.update(in_s12=in12, stale_obs=so, old_man=om, train_buckets=bk, n_train_keep=int(tr.sum()),
              phase_counts={train_s_ph: int((o['phase'][tr] == k).sum()) for k, train_s_ph in enumerate(['cruise', 'stop_hold', 'stop_done_go', 'lane_borrow', 'turn_approach', 'turn_reverse', 'turn_forward', 'turn_cusp'])})
    out.append(st); print(rel, st['n'], st['n_keep'], st['label'], json.dumps(st['dropped']), flush=True)
    del o
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), files=out, buckets=r1data.BUCKETS), open('logs/inventory.json', 'w'), indent=1)
print('INVENTORY DONE')
