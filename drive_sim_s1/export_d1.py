"""d1 viewer export: UNSIGNALISED intersection cases from EVAL-R2 (uns_h, uns_t, uns_aw), drivers = median seed of each trained arm
(BASE / +P / +MC / +ALL, same median rule as table_d1) + r2_s4 + expert. Order: cases where r2 or BASE failed and an arm succeeded,
then arm failures (BASE ok), then arms differ, then other failures, then all ok.
Out: ../drive_sim_x/d1/data/ui_scen_final/ (open ../drive_sim_x/d1/index.html?cat=final via a local http server).
Episodes are re-run with recording under the e1 flags (env); mismatches vs the EVAL-R2 json are reported (expected 0).
Y/5-way (night kind) and signal maps are not exported (other recorder)."""
import json, os, time, shutil, argparse
from multiprocessing import Pool
import scen, sets_e1
from scen_eval import run
from table_d1 import median_seed
from table_d1 import ARMS


def job(a):
    sl, seed, held, ctrl, ck = a
    scen.UNS_CTRL13 = ctrl
    try:
        return run(('uns', seed, held, True, ck)) if ck else run(('uns', seed, held, True))
    finally:
        scen.UNS_CTRL13 = ''


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=24); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--out', default='../drive_sim_x/d1/data/ui_scen_final')
    a = ap.parse_args()
    miss = [f for f in sets_e1.FLAGS if os.environ.get(f) != '1']
    assert not miss, miss
    EV = lambda n: json.load(open(f'data/eval_s/{n}_evalr2.json', encoding='utf-8'))
    E0 = {}
    for arm, ss in ARMS.items():
        ns = [f'd1_{arm}_s{s}' for s in ss]
        if all(os.path.exists(f'data/eval_s/{n}_evalr2.json') for n in ns):
            for n in ns: E0[n] = EV(n)
    arms = {}
    for arm, ss in ARMS.items():
        ns = [f'd1_{arm}_s{s}' for s in ss]
        if all(n in E0 for n in ns):
            arms[arm] = median_seed(ns, E0)
    arms['r2'] = 'r2_s4'; arms['expert'] = 'expert'
    CK = {k: (f'data/{m}.pt' if k not in ('r2', 'expert') else None) for k, m in arms.items()}
    CK['r2'] = '../drive_sim_r2/data/r2_s4.pt'
    E = {k: EV(m) for k, m in arms.items()}
    vdir = os.path.dirname(os.path.dirname(a.out)); os.makedirs(a.out, exist_ok=True)
    for fn in ('index.html', 'app.js'):
        shutil.copy(f'../drive_sim_x/rl1/{fn}', f'{vdir}/{fn}')
    if not os.path.exists(f'{vdir}/vendor'):
        shutil.copytree('../drive_sim_x/rl1/vendor', f'{vdir}/vendor')
    SL = {s[0]: s for s in sets_e1.EVAL_R2}
    tr = [k for k in arms if k not in ('r2', 'expert', 'base')]
    cand = []
    for sl in ('uns_h', 'uns_t', 'uns_aw'):
        R = {k: {r['seed']: r for r in E[k]['sets'][sl]['per_seed']} for k in E}
        for s in sorted(R['r2']):
            o = {k: R[k][s]['out'] for k in R}
            ok_arm = any(o[k] == 'ok' for k in tr)
            pr = 0 if ((o['r2'] != 'ok' or o.get('base', 'ok') != 'ok') and ok_arm) else 1 if (any(o[k] != 'ok' for k in tr) and o.get('base') == 'ok') \
                else 2 if len({o[k] for k in arms if k != 'expert'}) > 1 else 3 if any(v != 'ok' for v in o.values()) else 4
            cand.append((pr, sl, s, o))
    cand.sort(key=lambda x: (x[0], x[2]))
    pick = []
    for pr, k in ((0, 9), (1, 7), (2, 4), (3, 3), (4, 1)):
        pick += [c for c in cand if c[0] == pr][:k]
    pick = pick[:a.n]
    res = {}
    for name in arms:
        with Pool(a.procs) as p:
            res[name] = p.map(job, [(c[1], c[2], SL[c[1]][6], SL[c[1]][7], CK[name]) for c in pick], chunksize=1)
    mism = {name: [c[2] for i, c in enumerate(pick) if res[name][i]['out'] != c[3][name]] for name in res}
    rows_out = []; key = 'd1_uns'
    maps = [dict(key=key, label='무신호 교차로 (EVAL-R2) — d1 각 군 / r2 / 선생님', static=None)]
    why = {0: 'r2·BASE 실패 → 새 군 성공', 1: '새 군 실패 (BASE 성공)', 2: '운전자끼리 결과 다름', 3: '다른 실패', 4: '모두 성공'}
    for i, c in enumerate(pick):
        drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
        fn = f'{a.out}/ep_{key}_{c[2]}.json'
        json.dump(dict(map=key, seed=c[2], scen=scen.SCEN_KO['uns'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        rows_out.append(dict(map=key, fam='uns', held=SL[c[1]][6], seed=c[2], scen=scen.SCEN_KO['uns'], tags=res['expert'][i]['tags'] + [why[c[0]], c[1]],
                             out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                             turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
    KO = dict(base='BASE', p='+P (미래예측)', mc='+MC (어려운 판+반사실)', all='+ALL')
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=list(arms), ckpts=CK,
               driver_ko={**{k: f'{KO[k]} ({m})' for k, m in arms.items() if k in KO}, 'r2': '학생 r2 (r2_s4)', 'expert': '선생님'}, maps=maps, scen=[scen.SCEN_KO['uns']],
               rows=rows_out, rerun_mismatch=mism, inputs={k: f'data/eval_s/{m}_evalr2.json' for k, m in arms.items()},
               note='d1: 무신호 교차로 판 — r2/BASE 가 실패하고 새 군이 성공한 판 먼저. 각 군은 중앙값 seed.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(rows_out), 'mismatch', mism, flush=True)
