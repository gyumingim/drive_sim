"""rl2 viewer export: UNSIGNALISED intersection cases from INT-2 (uns2_h, uns2_t, uns2_aw), drivers rl2 (adopted RL seed, else best RL seed) /
control (best control seed) / r2 / expert. Order: r2 failed & RL ok, then RL failed & r2 ok, then control differs, then all ok.
Out: ../drive_sim_x/rl2/data/ui_scen_final/ (http://127.0.0.1:8850/rl2/index.html?cat=final). Episodes are re-run with recording;
mismatches vs the INT-2 json are reported (expected 0, deterministic)."""
import json, os, time, shutil, argparse
from multiprocessing import Pool
import scen, evalr1, evalint2
from scen_eval import run


def job(a):
    sl, fam, seed, held, ctrl, ck = a
    scen.UNS_CTRL13 = ctrl
    try:
        return run((fam, seed, held, True, ck)) if ck else run((fam, seed, held, True))
    finally:
        scen.UNS_CTRL13 = ''


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=20); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--out', default='../drive_sim_x/rl2/data/ui_scen_final')
    a = ap.parse_args()
    dec = json.load(open('data/eval_s/decision_rl2.json', encoding='utf-8'))
    EV = lambda n: json.load(open(f'data/eval_s/{n}_evalr1.json', encoding='utf-8'))
    IV = lambda n: json.load(open(f'data/eval_s/{n}_int2.json', encoding='utf-8'))
    best = lambda arm: max([f'{arm}_s{k}' for k in range(3)], key=lambda n: (EV(n)['total']['summary_score'], -EV(n)['total']['total_fault']))
    rlm = dec['adopted'] or best('rl'); ctm = best('ctl')
    arms = {'rl': rlm, 'ctl': ctm, 'r2': 'r2_s4', 'expert': 'expert'}
    CK = {'rl': f'data/{rlm}.pt', 'ctl': f'data/{ctm}.pt', 'r2': 'data/student_r2.pt', 'expert': None}
    E = {k: IV(m) for k, m in arms.items()}
    vdir = os.path.dirname(os.path.dirname(a.out)); os.makedirs(a.out, exist_ok=True)
    for fn in ('index.html', 'app.js'):
        shutil.copy(f'../drive_sim_x/cyc15/{fn}', f'{vdir}/{fn}')
    if not os.path.exists(f'{vdir}/vendor'):
        shutil.copytree('../drive_sim_x/cyc15/vendor', f'{vdir}/vendor')
    SL = {s[0]: s for s in evalint2.SLICES}
    cand = []
    for sl in ('uns2_h', 'uns2_t', 'uns2_aw'):
        R = {k: {r['seed']: r for r in E[k]['sets'][sl]['per_seed']} for k in E}
        for s in sorted(R['r2']):
            o = {k: R[k][s]['out'] for k in R}
            pr = 0 if (o['r2'] != 'ok' and o['rl'] == 'ok') else 1 if (o['rl'] != 'ok' and o['r2'] == 'ok') else 2 if o['ctl'] != o['r2'] else 3 if any(v != 'ok' for v in o.values()) else 4
            cand.append((pr, sl, s, o))
    cand.sort(key=lambda x: (x[0], x[2]))
    pick = []
    for pr, k in ((0, 8), (1, 6), (2, 3), (3, 2), (4, 1)):
        pick += [c for c in cand if c[0] == pr][:k]
    pick = pick[:a.n]
    res = {}
    for name in ('rl', 'ctl', 'r2', 'expert'):
        with Pool(a.procs) as p:
            res[name] = p.map(job, [(c[1], 'uns', c[2], SL[c[1]][6], SL[c[1]][7], CK[name]) for c in pick], chunksize=1)
    mism = {name: [c[2] for i, c in enumerate(pick) if res[name][i]['out'] != c[3][name]] for name in res}
    rows_out = []; key = 'rl2_uns'
    maps = [dict(key=key, label='무신호 교차로 (INT-2) — RL / 대조군 / r2 / 선생님', static=None)]
    why = {0: 'r2 실패 → RL 성공', 1: 'RL 실패 (r2 성공)', 2: '대조군만 다름', 3: '다른 운전자 실패', 4: '모두 성공'}
    for i, c in enumerate(pick):
        drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
        fn = f'{a.out}/ep_{key}_{c[2]}.json'
        json.dump(dict(map=key, seed=c[2], scen=scen.SCEN_KO['uns'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        rows_out.append(dict(map=key, fam='uns', held=SL[c[1]][6], seed=c[2], scen=scen.SCEN_KO['uns'], tags=res['expert'][i]['tags'] + [why[c[0]], c[1]],
                             out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                             turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['rl', 'ctl', 'r2', 'expert'], ckpts=CK,
               driver_ko={'rl': f'RL ({rlm})', 'ctl': f'대조군 DAgger ({ctm})', 'r2': '학생 r2 (r2_s4)', 'expert': '선생님'}, maps=maps, scen=[scen.SCEN_KO['uns']],
               rows=rows_out, rerun_mismatch=mism, inputs={k: f'data/eval_s/{m}_int2.json' for k, m in arms.items()},
               note='rl2: INT-2 무신호 교차로 판 — r2 가 실패하고 RL 이 성공한 판 먼저, 그다음 RL 실패 판, 대조군만 다른 판.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(rows_out), 'mismatch', mism, {n: [r['out'] for r in res[n]] for n in res})
