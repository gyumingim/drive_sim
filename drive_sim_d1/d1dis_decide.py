"""decisions.md section 3 rule applied to data/dis/dis_r2.json -> data/dis/decision.json (pooled over the 3 r2 seeds; per seed listed too)."""
import json, time
import d1run
R = json.load(open('data/dis/dis_r2.json')); rows = [r for r in R['rows'] if 'error' not in r]
def agg(rr):
    st = {k: sum(r['steps'][k] for r in rr) for k in ('n_near', 'dis_gt1.0_near', 'flo_gt1.0_near', 'n', 'dis_gt1.0', 'flo_gt1.0')}
    dr = st['dis_gt1.0_near'] / max(1, st['n_near']); fr = st['flo_gt1.0_near'] / max(1, st['n_near'])
    n = len(rr); fab = sum(r['A'] != r['B'] for r in rr); fac = sum(r['A'] != r['C'] for r in rr)
    a = sum((r['A'] != r['B']) and (r['A'] == r['C']) for r in rr); b = sum((r['A'] == r['B']) and (r['A'] != r['C']) for r in rr)
    x = sum(r['B'] == 'fault' and r['A'] != 'fault' for r in rr); y = sum(r['A'] == 'fault' and r['B'] != 'fault' for r in rr)
    s1 = dr >= 2 * fr and dr >= fr + 0.01
    s2 = (fab - fac) / max(1, n) >= 0.015 and d1run.mcnemar(a, b) < 0.1 and a > b
    s3 = x > y and d1run.mcnemar(x, y) < 0.1
    return dict(n=n, near_rate_dis=round(dr, 4), near_rate_floor=round(fr, 4), all_rate_dis=round(st['dis_gt1.0'] / max(1, st['n']), 4),
                all_rate_floor=round(st['flo_gt1.0'] / max(1, st['n']), 4), flip_AB=fab, flip_AC=fac, flip_disc=[a, b], flip_p=round(d1run.mcnemar(a, b), 4),
                fault_A=sum(r['A'] == 'fault' for r in rr), fault_B=sum(r['B'] == 'fault' for r in rr), fault_disc=[x, y], fault_p=round(d1run.mcnemar(x, y), 4),
                S1=s1, S2=s2, S3=s3, sensitive=bool(s1 or s2 or s3))
pooled = agg(rows); per = {n: agg([r for r in rows if r['name'] == n]) for n in sorted({r['name'] for r in rows})}
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['data/dis/dis_r2.json', 'decisions.md section 3'], pooled=pooled, per_seed=per,
           expert=R['summary']['expert'], adopt_distractor_data=pooled['sensitive'])
json.dump(out, open('data/dis/decision.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
