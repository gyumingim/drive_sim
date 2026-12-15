"""paired DEV comparison: python devcmp.py A B -> per slice outcome counts + changed episodes with causes"""
import json, sys, collections
import classify_e1
A, B = [json.load(open(f'dev/{n}.json', encoding='utf-8')) for n in sys.argv[1:3]]
ra = {(r['slice'], r['seed']): r for r in A['rows']}; rb = {(r['slice'], r['seed']): r for r in B['rows']}
for sl in sorted({k[0] for k in ra}):
    ks = [k for k in ra if k[0] == sl and k in rb]
    ca = collections.Counter(ra[k]['out'] for k in ks); cb = collections.Counter(rb[k]['out'] for k in ks)
    worse = [k for k in ks if ra[k]['out'] == 'ok' and rb[k]['out'] != 'ok']; better = [k for k in ks if ra[k]['out'] != 'ok' and rb[k]['out'] == 'ok']
    print(sl, len(ks), dict(ca), '->', dict(cb), 'worse', len(worse), 'better', len(better))
    for k in worse:
        r = rb[k]; r.setdefault('kind', 'scen')
        print('   NEW FAIL', k[1], r['out'], classify_e1.cause(r), (r.get('end_bind') or {}).get('kind'), (r.get('end_bind') or {}).get('chain'), (r.get('coll') or {}).get('why'), (r.get('coll') or {}).get('o_pers'))
    rem = collections.Counter(classify_e1.cause(rb[k]) for k in ks if rb[k]['out'] != 'ok')
    print('   remaining causes', dict(rem))
