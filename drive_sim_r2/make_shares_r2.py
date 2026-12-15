"""r2 STEP 2: shares = r1b shares (logs/shares_r1.json) unchanged for every family and floor; inside the obstacle family (7.5 %)
the new bucket obs/dag (r1b-driven obstacle DAgger, data/r2o_d*) gets 3.5 % of every batch, obs/other the remaining 4.0 %.
Writes logs/shares_r2.json"""
import json, time
R1 = json.load(open('logs/shares_r1.json'))
bd = dict(R1['bucket_draw']); OBS_DAG = 0.035
assert abs(bd['obs/other'] - 0.075) < 1e-9
bd['obs/other'] = round(0.075 - OBS_DAG, 6); bd['obs/dag'] = OBS_DAG
assert abs(sum(bd.values()) - 1) < 1e-6
out = dict(R1); out.update(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['logs/shares_r1.json (r1b recipe)', 'diag/r2_diag.md'], bucket_draw=bd,
                           floor=dict(R1['floor'], **{'obs/dag': 3.5}),
                           r2_note='only change vs r1b: obstacle family 7.5 % split into obs/other 4.0 % + obs/dag 3.5 % (new r1b-driven obstacle DAgger data); all other buckets identical')
json.dump(out, open('logs/shares_r2.json', 'w'), indent=1)
fam = {}
for b, v in bd.items(): fam[b.split('/')[0]] = fam.get(b.split('/')[0], 0) + v
print('bucket draw %:', {b: round(100 * v, 3) for b, v in bd.items()}); print('family draw %:', {f: round(100 * v, 2) for f, v in fam.items()})
