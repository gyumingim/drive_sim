"""v1 export: ~10 episodes from the e1 sim (e1 flags ON), drivers expert + r2 (r2_s4), for the 3D FSD-style viewer.
Run from anywhere: python export_v1.py  -> app/data/catalog.json + app/data/ep_*.json. Resumable (skips existing episode files).
Seeds: viewer range 2_900_000_000 + k (not EVAL-R1 1e9, DEV 3.1e9, EVAL-R2 4.0e9, FINAL-LOCK 5.0e9)."""
import json, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.abspath(os.path.join(HERE, '..', 'drive_sim_e1'))
CK = os.path.abspath(os.path.join(HERE, '..', 'drive_sim_r2', 'data', 'r2_s4.pt'))
OUT = os.path.join(HERE, 'app', 'data')
SEED0 = 2_900_000_000
# (key, kind, what, k, held)
JOBS = [('obs', 'scen', 'obs', 1, True), ('obs', 'scen', 'obs', 2, False), ('uns', 'scen', 'uns', 3, True), ('uns', 'scen', 'uns', 4, False),
        ('rot', 'scen', 'rot', 5, True), ('aly', 'scen', 'aly', 6, True), ('sch', 'scen', 'sch', 7, True), ('clo', 'scen', 'clo', 8, True),
        ('tee', 'night', 'tee', 9, None), ('five', 'night', 'five', 10, None)]


def _init():
    os.chdir(E1); sys.path.insert(0, E1)
    import evalr1
    sys.path.insert(0, evalr1.NIGHT_DIR)
    import unseen; unseen.register()
    import student_s; student_s.patch_planners()
    import scen, maps, sets_e1
    for f in sets_e1.FLAGS:
        for mod in (scen, maps):
            if hasattr(mod, f):
                setattr(mod, f, True)


def job(a):
    key, kind, what, k, held, drv = a
    seed = SEED0 + k
    ck = CK if drv == 'r2' else None
    if kind == 'scen':
        import scen_eval
        r = scen_eval.run((what, seed, held, True, ck)) if ck else scen_eval.run((what, seed, held, True))
        return dict(out=r['out'], static=r['ep']['static'], drv=r['ep']['drivers']['expert'], tags=r['tags'])
    import eval_maps, night_eval
    r = eval_maps.run((what, seed, drv, ck, True, 1))
    ep = r['ep']; marks = []
    for ev in ep['events']:
        lab = {'collision_car': '충돌', 'collision_ped': '보행자 충돌', 'red': '신호 위반', 'off_route': '경로 이탈'}.get(ev['type'], ev['type'])
        if ev.get('fault') is not None:
            lab += ' (자차 과실)' if ev['fault'] else ' (피할 수 없음)'
        marks.append(dict(t=ev['t'], kind='bad', label=lab))
    m = {kk: (float(r['m'][kk]) if kk in r['m'] else None) for kk in night_eval.KEEP}
    d = dict(metrics=r['m'], events=ep['events'], goal=ep['goal'], frames=ep['frames'], marks=marks, turns=[ep['turn']])
    return dict(out=night_eval.outcome(m), static=None, drv=d, tags=r['tags'])


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    todo = [j for j in JOBS if not os.path.exists(f'{OUT}/ep_{j[0]}_{SEED0 + j[3]}.json')]
    with Pool(3, initializer=_init) as p:
        res = p.map(job, [j + (d,) for j in todo for d in ('expert', 'r2')], chunksize=1)
    _init()
    import scen, maps, eval_maps
    for i, j in enumerate(todo):
        a, b = res[2 * i], res[2 * i + 1]
        seed = SEED0 + j[3]
        json.dump(dict(map=j[0], seed=seed, scen=j[2], static=a['static'], drivers=dict(expert=a['drv'], r2=b['drv']),
                       out=dict(expert=a['out'], r2=b['out']), tags=a['tags']),
                  open(f'{OUT}/ep_{j[0]}_{seed}.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    rows, mp = [], {}
    for j in JOBS:
        seed = SEED0 + j[3]; fn = f'ep_{j[0]}_{seed}.json'
        e = json.load(open(f'{OUT}/{fn}', encoding='utf-8'))
        lab = e['static']['label'] if e['static'] else maps.MAPS[j[2]].label
        if j[0] not in mp:
            mp[j[0]] = dict(key=j[0], label=scen.SCEN_KO.get(j[2], lab) if j[1] == 'scen' else lab,
                            static=None if j[1] == 'scen' else eval_maps.gmap_static(maps.MAPS[j[2]]))
        rows.append(dict(map=j[0], seed=seed, scen=mp[j[0]]['label'], tags=[lab] + (e['tags'] or []), out=e['out'], file='data/' + fn,
                         turns=e['drivers']['expert']['turns'], label=lab))
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['expert', 'r2'], driver_ko={'expert': '선생님', 'r2': '학생 r2'},
               maps=list(mp.values()), scen=sorted({r['scen'] for r in rows}), rows=rows,
               inputs=dict(sim=E1 + ' (scen.py/maps.py, e1 flags ON)', r2_ckpt=CK, seeds=f'{SEED0}+1..{len(JOBS)}'),
               note='v1: 3D 보기용 판 10개 (선생님 / 학생 r2).')
    json.dump(cat, open(f'{OUT}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(rows), [(r['map'], r['out']) for r in rows], f'{time.time() - t0:.0f}s')
