"""r1 viewer export (export_cyc15 pattern): the 3 scenario families where r1 (best seed) is worst vs s12 on EVAL-R1, r1 vs s12 vs expert.
Per family: slice episodes where some driver failed (fault/red/timeout/off) first, then all-ok ones; n per family.
Out: ../drive_sim_x/r1/data/ui_scen_final/ (viewer http://127.0.0.1:8850/r1/index.html?cat=final)."""
import json, os, time, shutil, argparse
from multiprocessing import Pool
import scen, evalr1
from scen_eval import run
SCENF = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch']


def job(a):
    sl, fam, seed, held, ctrl, ck = a
    scen.UNS_CTRL13 = ctrl
    r = run((fam, seed, held, True, ck)) if ck else run((fam, seed, held, True))
    scen.UNS_CTRL13 = ''
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=8); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--out', default='../drive_sim_x/r1/data/ui_scen_final')
    a = ap.parse_args()
    dec = json.load(open('data/eval_s/decision_r1b.json', encoding='utf-8'))
    best = dec['best_seed']; arms = {'r1': best, 's12': 's12'}; CK = {'r1': f'data/{best}.pt', 's12': 'data/student_s12.pt'}
    E = {k: json.load(open(f'data/eval_s/{m}_evalr1.json', encoding='utf-8')) for k, m in arms.items()}
    E['expert'] = json.load(open('data/eval_s/expert_evalr1.json', encoding='utf-8'))
    diff = {f: E['r1']['families'][f]['success'] - E['s12']['families'][f]['success'] for f in SCENF}
    worst = sorted(SCENF, key=lambda f: (diff[f], E['r1']['families'][f]['success']))[:3]
    print('worst families (r1 - s12 success):', {f: round(diff[f], 4) for f in worst}, flush=True)
    vdir = os.path.dirname(os.path.dirname(a.out)); os.makedirs(a.out, exist_ok=True)
    for fn in ('index.html', 'app.js'):
        shutil.copy(f'../drive_sim_x/cyc15/{fn}', f'{vdir}/{fn}')
    if not os.path.exists(f'{vdir}/vendor'):
        shutil.copytree('../drive_sim_x/cyc15/vendor', f'{vdir}/vendor')
    SL = {s[0]: s for s in evalr1.SLICES}
    rows_out, mism, maps = [], {}, []
    for f in worst:
        cand = []
        for sl, fam, kind, what, s0, n, held, ctrl in evalr1.SLICES:
            if fam != f:
                continue
            R = {k: {r['seed']: r for r in E[k]['sets'][sl]['per_seed']} for k in E}
            for s in sorted(R['r1']):
                outs = {k: R[k][s]['out'] for k in R}
                cand.append((0 if outs['r1'] != 'ok' else 1 if any(o != 'ok' for o in outs.values()) else 2, sl, s, outs))
        cand.sort(key=lambda x: (x[0], x[1], x[2]))
        pick = [c for c in cand if c[0] == 0][:a.n - 2]; pick += [c for c in cand if c[0] > 0][:a.n - len(pick)]
        res = {}
        for name, ck in [('r1', CK['r1']), ('s12', CK['s12']), ('expert', None)]:
            with Pool(a.procs) as p:
                res[name] = p.map(job, [(c[1], f, c[2], SL[c[1]][6], SL[c[1]][7], ck) for c in pick], chunksize=1)
        for name in res:
            mism[f'{f}:{name}'] = [c[2] for i, c in enumerate(pick) if res[name][i]['out'] != c[3][name]]
        key = f'r1_{f}'; maps.append(dict(key=key, label=f'{scen.SCEN_KO[f]} (EVAL-R1, r1 이 s12 보다 {100 * diff[f]:+.1f}pp)', static=None))
        for i, c in enumerate(pick):
            drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
            fn = f'{a.out}/ep_{key}_{c[2]}.json'
            json.dump(dict(map=key, seed=c[2], scen=scen.SCEN_KO[f], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
            rows_out.append(dict(map=key, fam=f, held=SL[c[1]][6], seed=c[2], scen=scen.SCEN_KO[f], tags=res['expert'][i]['tags'], out={n: res[n][i]['out'] for n in res},
                                 file='data/ui_scen_final/' + os.path.basename(fn), turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
        print(f, {n: [r['out'] for r in res[n]] for n in res}, flush=True)
    print('rerun mismatches vs EVAL-R1 json:', mism)
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['r1', 's12', 'expert'], ckpts=CK, driver_ko={'r1': f'학생 r1 ({best})', 's12': '학생 s12', 'expert': '선생님'},
               maps=maps, scen=[scen.SCEN_KO[f] for f in worst], rows=rows_out, rerun_mismatch=mism,
               note=f'r1: EVAL-R1 에서 r1 ({best}) 이 s12 보다 가장 나쁜 계열 3 개 — r1 / s12 / 선생님. r1 이 실패한 판 먼저.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(rows_out))
