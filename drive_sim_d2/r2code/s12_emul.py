"""Emulate the s12 (run_c15.sh ARM=H) sampler on the inventory: uniform over all train samples (incl. weight 0) x 0.5 + recent 8 files x 0.5;
src_mult applied (approx.: min(w*mult, 6)). Prints effective draw (w>0 samples) and loss shares per bucket and family, and the same for
'all r1 files, uniform over w>0 samples' (natural shares, no sampler)."""
import json, sys
import r1data
inv = json.load(open('logs/inventory.json'))
B = r1data.BUCKETS; fam = lambda b: b.split('/')[0]
fs = [f for f in inv['files'] if f['in_s12']]
nall = sum(f['n_train_all'] for f in fs); rec = [f for f in fs if any(r in f['file'] for r in r1data.S12_RECENT)]
nrec = sum(f['n_train_all'] for f in rec)
assert len(rec) == 8, len(rec)
draw = {b: 0.0 for b in B}; loss = {b: 0.0 for b in B}; bf = {}
for f in fs:
    pr = 0.5 / nall + (0.5 / nrec if f in rec else 0.0)
    for b, v in f['train_buckets'].items():
        draw[b] += v['n'] * pr; loss[b] += v['w12sum'] * pr
        bf.setdefault(b, {})[f['file'].split('/')[-1]] = v['n'] * pr
D, L = sum(draw.values()), sum(loss.values())
nat = {b: sum(f['train_buckets'].get(b, {}).get('n', 0) for f in inv['files']) for b in B}; N = sum(nat.values())
natw = {b: sum(f['train_buckets'].get(b, {}).get('wsum', 0) for f in inv['files']) for b in B}; NW = sum(natw.values())
out = dict(created=inv['created'], s12_draw={b: round(100 * draw[b] / D, 3) for b in B}, s12_loss={b: round(100 * loss[b] / L, 3) for b in B},
           all_n={b: nat[b] for b in B}, natural_draw={b: round(100 * nat[b] / N, 3) for b in B}, natural_loss={b: round(100 * natw[b] / NW, 3) for b in B},
           s12_bucket_top_files={b: sorted(((k, round(100 * v / draw[b], 1)) for k, v in bf[b].items()), key=lambda x: -x[1])[:4] for b in bf})
for k in ('s12_draw', 's12_loss', 'natural_draw', 'natural_loss'):
    out[k + '_fam'] = {}
    for b, v in out[k].items():
        out[k + '_fam'][fam(b)] = round(out[k + '_fam'].get(fam(b), 0) + v, 2)
json.dump(out, open('logs/s12_emul.json', 'w'), indent=1)
print(f"{'bucket':14s} {'n_all':>8s} {'s12draw':>8s} {'s12loss':>8s} {'natdraw':>8s} {'natloss':>8s}")
for b in B:
    print(f"{b:14s} {nat[b]:8d} {out['s12_draw'][b]:8.3f} {out['s12_loss'][b]:8.3f} {out['natural_draw'][b]:8.3f} {out['natural_loss'][b]:8.3f}")
for k in ('s12_draw_fam', 's12_loss_fam', 'natural_draw_fam', 'natural_loss_fam'):
    print(k, json.dumps(out[k]))
print(json.dumps(out['s12_bucket_top_files']))
