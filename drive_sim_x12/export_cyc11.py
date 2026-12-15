"""cyc11 viewer export: post-turn stop-sign episodes (clo, final seeds 930000..) driven by fix / control / data-scale arms (same training seed)
and the expert. Seeds: turnaround episodes where some arm violated the stop sign after the turn (out=red) first, then all-ok ones.
python export_cyc11.py --sd 0 --n 9   (reads data/eval_s/c11{f,c,s}_s{SD}_final11.json)
Out: ../drive_sim_x/cyc11/data/ui_scen_final/ (viewer copy http://127.0.0.1:8850/cyc11/index.html?cat=final; original viewer untouched)."""
import argparse, json, os, time
from multiprocessing import Pool
import scen
from scen_eval import run


def job(a):
    fam, seed, ck = a
    return run((fam, seed, True, True, ck)) if ck else run((fam, seed, True, True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sd', type=int, default=0); ap.add_argument('--n', type=int, default=9); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default='../drive_sim_x/cyc11/data/ui_scen_final')
    a = ap.parse_args()
    arms = dict(fix=f'c11f_s{a.sd}', ctl=f'c11c_s{a.sd}', scale=f'c11s_s{a.sd}')
    R = {k: {r['seed']: r for r in json.load(open(f'data/eval_s/{m}_final11.json', encoding='utf-8'))['sets']['scen_clo_test']['per_seed']} for k, m in arms.items()}
    tr = [s for s, r in R['ctl'].items() if (r.get('det') or {}).get('kind') == 'turnaround']
    red = [s for s in tr if any(R[k][s]['out'] == 'red' for k in R)]
    ok = [s for s in tr if all(R[k][s]['out'] == 'ok' for k in R)]
    seeds = red[:a.n - 2]; seeds += ok[:a.n - len(seeds)]
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for name, ck in [(k, f'data/{m}.pt') for k, m in arms.items()] + [('expert', None)]:
        with Pool(a.procs) as p:
            res[name] = p.map(job, [('clo', s, ck) for s in seeds], chunksize=1)
    out_rows = []
    for i, s in enumerate(seeds):
        drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
        fn = f'{a.out}/ep_clo_h_{s}.json'
        json.dump(dict(map='clo_h', seed=s, scen=scen.SCEN_KO['clo'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        out_rows.append(dict(map='clo_h', fam='clo', held=True, seed=s, scen=scen.SCEN_KO['clo'], tags=res['ctl'][i]['tags'],
                             out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                             turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['fix', 'ctl', 'scale', 'expert'], ckpts={k: f'data/{m}.pt' for k, m in arms.items()},
               driver_ko=dict(fix='학생 고친 군 (라벨)', ctl='학생 통제 군', scale='학생 자료 3배 군', expert='선생님'),
               maps=[dict(key='clo_h', label='막다른 길 전환 뒤 일시정지 · 최종 시험', static=None)], scen=[scen.SCEN_KO['clo']], rows=out_rows,
               note=f'cyc11: 전환 뒤 일시정지 판 (새 최종 시드 930000–199, x11 코드) — 고친 군 / 통제 군 / 자료 3배 군 (학습 시드 {a.sd}) / 선생님. 위반 있는 판 먼저.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(out_rows), 'episodes', {n: [r['out'] for r in res[n]] for n in res})
