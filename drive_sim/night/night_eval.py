"""Fixed overnight evaluation suite (same seeds every cycle). No training, no sim changes.
  orig   : original map (sim.World), seeds 100000-100099, dead zone 0.5            (eval.run)
  tee/skew/narrow/double/curve : held-out maps, seeds 200000-200049, defensive  (eval_maps.run)
  pers   : personality-heavy test (ctrl layout, PMIX_TEST), seeds 300000-300299
  yjunc/five : truly unseen road types (night/unseen.py, eval only), seeds 400000-400049
Usage: python night/night_eval.py --drivers expert,r3=data/student_r3.pt,r4=data/student_r4.pt [--force]
Writes night/eval/<name>.json (per-seed metrics + failure context) and night/results.json (summary table vs r4)."""
import sys, os, json, time, argparse, math
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'night'))
import unseen
unseen.register()
import eval as ev0, eval_maps
from multiprocessing import Pool

SETS = [('orig', range(100000, 100100))] + [(m, range(200000, 200050)) for m in ['tee', 'skew', 'narrow', 'double', 'curve']] + \
       [('pers', range(300000, 300300)), ('yjunc', range(400000, 400050)), ('five', range(400000, 400050)), ('persbig', range(500000, 501000))]
SET_KO = dict(orig='원래 교차로', tee='T자', skew='기울어진', narrow='좁은 차로', double='교차로 2개', curve='굽은 길', pers='성격 많은 (300)',
              yjunc='Y자 (처음 보는)', five='5갈래 (처음 보는)', persbig='성격 많은 진단용 (1000)')
KEEP = ['completed', 'collision_car', 'collision_ped', 'coll_fault', 'coll_unavoid', 'red', 'off_route', 'timeout', 'avg_speed', 'steps']


def job(a):
    st, seed, name, ckpt = a
    if st == 'orig':
        r = ev0.run((seed, 'expert' if ckpt is None else 'student', ckpt, False, 0.5))
        m = r['m']; ctx = None
    else:
        r = eval_maps.run(('pers' if st == 'persbig' else st, seed, name if ckpt else 'expert', ckpt, False, 1)); m = r['m']; ctx = r['ctx']
    m = {k: (float(m[k]) if k in m else None) for k in KEEP}
    if st == 'orig':   # no fault split on the original map: every collision counts as at-fault
        m['coll_fault'] = float(m['collision_car'] or m['collision_ped']); m['coll_unavoid'] = 0.0
    return st, seed, dict(seed=seed, m=m, ctx=ctx, tags=r.get('tags'))


def outcome(m):
    if m['collision_car'] or m['collision_ped']:
        return 'fault' if m['coll_fault'] else 'unavoid'
    if m['off_route']:
        return 'off'
    if m['red']:
        return 'red'
    if m['timeout'] or not m['completed']:
        return 'timeout'
    return 'ok'


def summ(rows):
    n = len(rows); o = [outcome(r['m']) for r in rows]
    f = lambda k: sum(x == k for x in o) / n
    return dict(n=n, success=f('ok'), completed=sum(r['m']['completed'] for r in rows) / n, coll_fault=f('fault'), coll_unavoid=f('unavoid'),
                red=sum(r['m']['red'] > 0 for r in rows) / n, off=f('off'), timeout=f('timeout'))


def evaluate(name, ckpt, procs=8, only=None):
    sets = [(st, ss) for st, ss in SETS if only is None or st in only]
    jobs = [(st, s, name, ckpt) for st, ss in sets for s in ss]
    out = {st: [] for st, _ in sets}
    with Pool(procs) as p:
        for st, s, row in p.imap_unordered(job, jobs, chunksize=2):
            out[st].append(row)
    for st in out:
        out[st].sort(key=lambda r: r['seed'])
    return dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), name=name, ckpt=ckpt, sets={st: dict(per_seed=out[st], summary=summ(out[st])) for st in out})


def paired(a, b, key='fault'):
    """b vs a on the same seeds: counts of seeds where only a / only b has the outcome (McNemar discordant pairs)."""
    oa = {r['seed']: outcome(r['m']) for r in a}; ob = {r['seed']: outcome(r['m']) for r in b}
    hit = (lambda o: o != 'ok') if key == 'fail' else (lambda o: o == key)
    only_a = sum(hit(oa[s]) and not hit(ob[s]) for s in oa); only_b = sum(hit(ob[s]) and not hit(oa[s]) for s in oa)
    return only_a, only_b


def results():
    E = {}
    for f in sorted(os.listdir('night/eval')):
        if f.endswith('.json'):
            d = json.load(open('night/eval/' + f, encoding='utf-8')); E[d['name']] = d
    tab = {}
    for nm, d in E.items():
        tab[nm] = {}
        for st, v in d['sets'].items():
            s = dict(v['summary'])
            if 'r4' in E and nm != 'r4':
                b = E['r4']['sets'][st]['per_seed']
                s['vs_r4_fault'] = paired(b, v['per_seed'], 'fault'); s['vs_r4_fail'] = paired(b, v['per_seed'], 'fail')
            s['se_fault'] = math.sqrt(max(s['coll_fault'] * (1 - s['coll_fault']), 1e-9) / s['n'])
            tab[nm][st] = s
    json.dump(dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'), set_ko=SET_KO, sets=[s for s, _ in SETS], drivers=list(E), table=tab),
              open('night/results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    return tab


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--drivers', default='')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs('night/eval', exist_ok=True)
    for spec in [x for x in a.drivers.split(',') if x]:
        name, ckpt = (spec.split('=') + [None])[:2]
        fn = f'night/eval/{name}.json'
        old = json.load(open(fn, encoding='utf-8')) if os.path.exists(fn) and not a.force else None
        miss = None if old is None else [st for st, _ in SETS if st not in old['sets']]
        if miss == []:
            print('cached', name); continue
        t0 = time.time(); r = evaluate(name, ckpt, only=miss)
        if old is not None:
            old['sets'].update(r['sets']); old['updated'] = r['created']; r = old
        json.dump(r, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
        print('EVAL', name, json.dumps({st: {k: round(v, 3) for k, v in r['sets'][st]['summary'].items() if k in ('success', 'coll_fault', 'coll_unavoid', 'timeout')} for st in r['sets']}, ensure_ascii=False), f'{time.time() - t0:.0f}s', flush=True)
    results()
