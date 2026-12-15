"""rl1 control: shares = r2 shares (logs/shares_r2.json) x 0.85 + new buckets '<family>/cdag' = 15 % of every batch, split by the families'
sample counts in data/ctl_d<K>.npz (natural proportions of the RL scenario mix). python make_shares_ctl.py K -> logs/shares_ctl<K>.json"""
import json, sys, time
import scen
K = int(sys.argv[1]); CTL = 0.20   # rl2: 20 %
R2 = json.load(open('logs/shares_r2.json')); info = json.load(open(f'data/ctl_d{K}_info.json'))
FAMS = ['map'] + list(scen.FAMILIES)
cnt = {FAMS[int(s) + 1]: n for s, n in info['samples_by_src'].items()}; tot = sum(cnt.values())
bd = {b: round(v * (1 - CTL), 7) for b, v in R2['bucket_draw'].items()}
for f, n in cnt.items():
    bd[f + '/cdag'] = round(CTL * n / tot, 7)
assert abs(sum(bd.values()) - 1) < 1e-5
out = dict(R2); out.update(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['logs/shares_r2.json', f'data/ctl_d{K}_info.json'], bucket_draw=bd,
                           ctl_note='rl2: r2 shares x 0.80 + <family>/cdag 20 % (r2-driven DAgger on the rl2 scenario mix MIX2)', ctl_counts=cnt)
json.dump(out, open(f'logs/shares_ctl{K}.json', 'w'), indent=1)
print({b: round(100 * v, 2) for b, v in bd.items() if 'cdag' in b})
