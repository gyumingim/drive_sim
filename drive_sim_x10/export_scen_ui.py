"""Viewer export of the adopted student vs the expert on the FINAL seeds (scenario families).
python export_scen_ui.py --ckpt CKPT --name s2 --eval data/eval_s/s2_final.json --out ../drive_sim_x/data/ui_scen_final [--fail 4 --ok 2]
Per family: up to --fail student failures (all kinds) + --ok successes. Each episode file holds both drivers (expert, student)."""
import argparse, json, os, time
from multiprocessing import Pool
import scen
from scen_eval import run

_CK = None


def job(a):
    fam, seed, ck = a
    return run((fam, seed, True, True, ck)) if ck else run((fam, seed, True, True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--name', required=True); ap.add_argument('--eval', required=True)
    ap.add_argument('--out', default='../drive_sim_x/data/ui_scen_final'); ap.add_argument('--fail', type=int, default=4); ap.add_argument('--ok', type=int, default=2)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    ev = json.load(open(a.eval, encoding='utf-8'))['sets']
    pick = []
    for f in scen.FAMILIES:
        rows = ev[f'scen_{f}_test']['per_seed']
        bad = [r for r in rows if r['out'] != 'ok'][:a.fail]; good = [r for r in rows if r['out'] == 'ok'][:a.ok]
        pick += [(f, r['seed']) for r in bad + good]
    os.makedirs(a.out, exist_ok=True)
    # one pool per driver (the student net is loaded once per worker process)
    with Pool(a.procs) as p:
        st = p.map(job, [(f, s, a.ckpt) for f, s in pick], chunksize=1)
    with Pool(a.procs) as p:
        ex = p.map(job, [(f, s, None) for f, s in pick], chunksize=1)
    rows = []
    for (f, s), rs, re in zip(pick, st, ex):
        mk = f + '_h'; fn = f'{a.out}/ep_{mk}_{s}.json'
        drivers = dict(expert=re['ep']['drivers']['expert'], student=rs['ep']['drivers']['expert'])
        json.dump(dict(map=mk, seed=s, scen=scen.SCEN_KO[f], static=re['ep']['static'], drivers=drivers), open(fn, 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        rows.append(dict(map=mk, fam=f, held=True, seed=s, scen=scen.SCEN_KO[f], tags=rs['tags'], out=dict(expert=re['out'], student=rs['out']),
                         file=fn.replace('../drive_sim_x/', ''), turns=re['ep']['drivers']['expert']['turns'], label=re['ep']['static']['label']))
    maps_ = [dict(key=f + '_h', label=scen.SCEN_KO[f] + ' · 최종 시험', static=None) for f in scen.FAMILIES]
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['student', 'expert'], driver_ko=dict(student=f'학생 {a.name}', expert='선생님'),
               maps=maps_, scen=[scen.SCEN_KO[f] for f in scen.FAMILIES], rows=rows,
               note=f'최종 시험 시드 900100–299 중 학생 {a.name} 의 실패 (계열당 최대 {a.fail}) + 성공 ({a.ok}). 같은 시드의 선생님 주행 포함.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(rows), 'episodes to', a.out)
