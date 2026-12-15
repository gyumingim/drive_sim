"""r1 STEP B: fixed share recipe. Family draw targets = s12 effective draw shares (logs/s12_emul.json), rounded; inside a family the
buckets get their natural (uniform-over-samples) share, raised to the FLOOR where below it; the excess is taken from '<fam>/other'.
Writes logs/shares_r1.json."""
import json, time
import r1data
E = json.load(open('logs/s12_emul.json'))
FAM_T = dict(map=21.0, rot=7.0, uns=32.0, obs=7.5, clo=25.0, aly=4.0, sch=3.5)          # % of every batch (draw), sums to 100
FLOOR = {'uns/ovs': 0.15, 'clo/ovs': 0.35, 'clo/postturn': 1.5, 'clo/turn': 7.0, 'uns/aw': 2.5, 'uns/launch': 1.5}   # % of every batch
assert abs(sum(FAM_T.values()) - 100) < 1e-9
n = E['all_n']; out = {}
for f, t in FAM_T.items():
    bs = [b for b in r1data.BUCKETS if b.startswith(f + '/')]
    tot = sum(n[b] for b in bs)
    for b in bs:
        out[b] = t * n[b] / tot
    for b in bs:
        if b in FLOOR and out[b] < FLOOR[b]:
            out[f + '/other'] -= FLOOR[b] - out[b]; out[b] = FLOOR[b]
    assert out[f + '/other'] > 0
tot = sum(out.values())
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['logs/s12_emul.json', 'logs/inventory.json'], family_target=FAM_T, floor=FLOOR,
               bucket_draw={b: round(v / tot, 6) for b, v in out.items()},
               s12_effective_draw=E['s12_draw'], natural_draw=E['natural_draw']), open('logs/shares_r1.json', 'w'), indent=1)
print(f"{'bucket':14s} {'r1 %':>7s} {'floor':>6s} {'s12 %':>7s} {'natural %':>9s}")
for b in r1data.BUCKETS:
    print(f"{b:14s} {out[b]:7.3f} {FLOOR.get(b, 0):6.2f} {E['s12_draw'][b]:7.3f} {E['natural_draw'][b]:9.3f}")
