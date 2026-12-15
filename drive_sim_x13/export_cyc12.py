"""cyc12 viewer export: unsignalized-intersection episodes (uns, final seeds 940000..) driven by several checkpoints + the expert.
Seeds: episodes where some student had an at-fault collision first, then all-ok ones.
python export_cyc12.py --drivers "adopted=c12d_s1,ctl=c12c_s1,s10=s10" --n 12   (reads data/eval_s/<model>_final12.json; ckpt data/<model>.pt, s10 -> data/student_s10.pt)
Out: ../drive_sim_x/cyc12/data/ui_scen_final/ (viewer copy http://127.0.0.1:8850/cyc12/index.html?cat=final; original viewer untouched)."""
import argparse, json, os, time
from multiprocessing import Pool
import scen
from scen_eval import run
CK = dict(s10='data/student_s10.pt', s9='data/student_s9.pt')


def job(a):
    fam, seed, ck = a
    return run((fam, seed, True, True, ck)) if ck else run((fam, seed, True, True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--drivers', required=True); ap.add_argument('--ko', default=''); ap.add_argument('--n', type=int, default=12); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default='../drive_sim_x/cyc12/data/ui_scen_final')
    a = ap.parse_args()
    arms = dict(x.split('=') for x in a.drivers.split(','))
    ko = dict(x.split('=') for x in a.ko.split(',')) if a.ko else {}
    R = {k: {r['seed']: r for r in json.load(open(f'data/eval_s/{m}_final12.json', encoding='utf-8'))['sets']['scen_uns_test']['per_seed']} for k, m in arms.items()}
    k0 = list(R)[0]; ss = sorted(R[k0])
    bad = [s for s in ss if any(R[k][s]['out'] == 'fault' for k in R)]
    ok = [s for s in ss if all(R[k][s]['out'] == 'ok' for k in R)]
    seeds = bad[:a.n - 2]; seeds += ok[:a.n - len(seeds)]
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for name, ck in [(k, CK.get(m, f'data/{m}.pt')) for k, m in arms.items()] + [('expert', None)]:
        with Pool(a.procs) as p:
            res[name] = p.map(job, [('uns', s, ck) for s in seeds], chunksize=1)
    for name in arms:   # recorded rerun must match the final-table outcome (determinism check)
        mism = [s for i, s in enumerate(seeds) if res[name][i]['out'] != R[name][s]['out']]
        print(name, 'rerun mismatches vs final json:', mism)
    out_rows = []
    for i, s in enumerate(seeds):
        drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
        fn = f'{a.out}/ep_uns_h_{s}.json'
        json.dump(dict(map='uns_h', seed=s, scen=scen.SCEN_KO['uns'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        out_rows.append(dict(map='uns_h', fam='uns', held=True, seed=s, scen=scen.SCEN_KO['uns'], tags=res['expert'][i]['tags'],
                             out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                             turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
    drivers = list(arms) + ['expert']
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=drivers, ckpts={k: CK.get(m, f'data/{m}.pt') for k, m in arms.items()},
               driver_ko={**{k: ko.get(k, f'학생 {m}') for k, m in arms.items()}, 'expert': '선생님'},
               maps=[dict(key='uns_h', label='무신호 교차로 · 최종 시험', static=None)], scen=[scen.SCEN_KO['uns']], rows=out_rows,
               note='cyc12: 무신호 교차로 (새 최종 시드 940000–199, x12 코드) — ' + ' / '.join(f"{k}={m}" for k, m in arms.items()) + ' / 선생님. 과실 충돌 있는 판 먼저.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(out_rows), 'episodes', {n: [r['out'] for r in res[n]] for n in res})
