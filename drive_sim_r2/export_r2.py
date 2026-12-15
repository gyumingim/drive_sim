"""r2 viewer export: OBSTACLE cases (EVAL-R1 obs_h + obs_t), drivers r2 (best seed) / r1b (r1b_s2 = best r1b seed) / s12 / expert.
Order: r1b failed & r2 ok (the fix) first, then r2 failed, then others. Out: ../drive_sim_x/r2/data/ui_scen_final/ (http://127.0.0.1:8850/r2/index.html?cat=final).
Episodes are re-run with recording; mismatches vs the EVAL-R1 json are reported (expected 0, deterministic)."""
import json, os, time, shutil, argparse
from multiprocessing import Pool
import scen, evalr1
from scen_eval import run


def job(a):
    sl, fam, seed, held, ctrl, ck = a
    return run((fam, seed, held, True, ck)) if ck else run((fam, seed, held, True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=16); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default='../drive_sim_x/r2/data/ui_scen_final')
    a = ap.parse_args()
    dec = json.load(open('data/eval_s/decision_r2.json', encoding='utf-8'))
    best = dec['best_seed']; arms = {'r2': best, 'r1b': 'r1b_s2', 's12': 's12', 'expert': 'expert'}
    CK = {'r2': f'data/{best}.pt', 'r1b': 'data/r1b_s2.pt', 's12': 'data/student_s12.pt', 'expert': None}
    E = {k: json.load(open(f'data/eval_s/{m}_evalr1.json', encoding='utf-8')) for k, m in arms.items()}
    vdir = os.path.dirname(os.path.dirname(a.out)); os.makedirs(a.out, exist_ok=True)
    for fn in ('index.html', 'app.js'):
        shutil.copy(f'../drive_sim_x/cyc15/{fn}', f'{vdir}/{fn}')
    if not os.path.exists(f'{vdir}/vendor'):
        shutil.copytree('../drive_sim_x/cyc15/vendor', f'{vdir}/vendor')
    SL = {s[0]: s for s in evalr1.SLICES}
    cand = []
    for sl in ('obs_h', 'obs_t'):
        R = {k: {r['seed']: r for r in E[k]['sets'][sl]['per_seed']} for k in E}
        for s in sorted(R['r2']):
            o = {k: R[k][s]['out'] for k in R}
            pr = 0 if (o['r1b'] != 'ok' and o['r2'] == 'ok') else 1 if o['r2'] != 'ok' else 2 if any(v != 'ok' for v in o.values()) else 3
            cand.append((pr, sl, s, o))
    cand.sort(key=lambda x: (x[0], x[1] != 'obs_h', x[2]))
    pick = []
    for pr, k in ((0, 7), (1, 5), (2, 2), (3, 2)):
        pick += [c for c in cand if c[0] == pr][:k]
    pick = pick[:a.n]
    res = {}
    for name in ('r2', 'r1b', 's12', 'expert'):
        with Pool(a.procs) as p:
            res[name] = p.map(job, [(c[1], 'obs', c[2], SL[c[1]][6], SL[c[1]][7], CK[name]) for c in pick], chunksize=1)
    mism = {name: [c[2] for i, c in enumerate(pick) if res[name][i]['out'] != c[3][name]] for name in res}
    rows_out = []; key = 'r2_obs'
    maps = [dict(key=key, label='장애물 회피 (EVAL-R1) — r2 / r1b / s12 / 선생님', static=None)]
    why = {0: 'r1b 실패 → r2 성공', 1: 'r2 실패', 2: '다른 운전자 실패', 3: '모두 성공'}
    for i, c in enumerate(pick):
        drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
        fn = f'{a.out}/ep_{key}_{c[2]}.json'
        json.dump(dict(map=key, seed=c[2], scen=scen.SCEN_KO['obs'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        rows_out.append(dict(map=key, fam='obs', held=SL[c[1]][6], seed=c[2], scen=scen.SCEN_KO['obs'], tags=res['expert'][i]['tags'] + [why[c[0]], c[1]],
                             out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                             turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['r2', 'r1b', 's12', 'expert'], ckpts=CK,
               driver_ko={'r2': f'학생 r2 ({best})', 'r1b': '학생 r1b (r1b_s2)', 's12': '학생 s12', 'expert': '선생님'}, maps=maps, scen=[scen.SCEN_KO['obs']],
               rows=rows_out, rerun_mismatch=mism, inputs={k: f'data/eval_s/{m}_evalr1.json' for k, m in arms.items()},
               note='r2: 장애물 판 — r1b 가 실패하고 r2 가 성공한 판 먼저, 그다음 r2 실패 판.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(rows_out), 'mismatch', mism, {n: [r['out'] for r in res[n]] for n in res})
