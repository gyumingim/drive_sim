"""cyc14 viewer export: final-seed (960000..) dead-end turnaround episodes (clo: post-turn stop) and the all-way-stop slice (uns_aw, held=False allstop),
driven by the feature / control checkpoints (+ s10) and the expert. Per slice: episodes where some driver had an at-fault collision or a stop violation first, then all-ok ones (clo: turnaround episodes only).
python export_cyc14.py --drivers "F=c14f_s0,B=c14b_s0,s10=s10" --n 8   (reads data/eval_s/<model>_final.json; ckpt data/<model>.pt, s10 -> data/student_s10.pt)
Out: ../drive_sim_x/cyc14/data/ui_scen_final/ (viewer http://127.0.0.1:8850/cyc14/index.html?cat=final)."""
import argparse, json, os, time, shutil
from multiprocessing import Pool
import scen
from scen_eval import run
CK = dict(s10='data/student_s10.pt', s9='data/student_s9.pt')
SL = dict(clo=(True, '', 'clo', '막다른 길 → 방향 전환 뒤 일시정지 (최종)'), uns_aw=(False, 'allstop', 'uns_aw', '4방향 일시정지 (최종)'))


def job(a):
    sl, seed, ck = a
    held, ctrl = SL[sl][:2]
    scen.UNS_CTRL13 = ctrl
    fam = 'clo' if sl == 'clo' else 'uns'
    r = run((fam, seed, held, True, ck)) if ck else run((fam, seed, held, True))
    scen.UNS_CTRL13 = ''
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--drivers', required=True); ap.add_argument('--ko', default=''); ap.add_argument('--n', type=int, default=8); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--out', default='../drive_sim_x/cyc14/data/ui_scen_final')
    a = ap.parse_args()
    arms = dict(x.split('=') for x in a.drivers.split(','))
    ko = dict(x.split('=') for x in a.ko.split(',')) if a.ko else {}
    os.makedirs(a.out, exist_ok=True)
    out_rows = []; mism_all = {}
    for sl, (held, ctrl, mkey, mlab) in SL.items():
        R = {k: {r['seed']: r for r in json.load(open(f'data/eval_s/{m}_final.json', encoding='utf-8'))['sets'][sl]['per_seed']} for k, m in arms.items()}
        k0 = list(R)[0]; ss = sorted(R[k0])
        if sl == 'clo':
            ss = [s for s in ss if all((R[k][s].get('det') or {}).get('kind') == 'turnaround' for k in R)]
        bad = [s for s in ss if any(R[k][s]['out'] in ('fault', 'red') for k in R)]
        ok = [s for s in ss if all(R[k][s]['out'] == 'ok' for k in R)]
        seeds = bad[:a.n - 2]; seeds += ok[:a.n - len(seeds)]
        res = {}
        for name, ck in [(k, CK.get(m, f'data/{m}.pt')) for k, m in arms.items()] + [('expert', None)]:
            with Pool(a.procs) as p:
                res[name] = p.map(job, [(sl, s, ck) for s in seeds], chunksize=1)
        for name in arms:   # recorded rerun must match the final-table outcome (determinism check)
            mism_all[f'{sl}:{name}'] = [s for i, s in enumerate(seeds) if res[name][i]['out'] != R[name][s]['out']]
        for i, s in enumerate(seeds):
            drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
            fn = f'{a.out}/ep_{mkey}_{s}.json'
            json.dump(dict(map=mkey, seed=s, scen=scen.SCEN_KO['clo' if sl == 'clo' else 'uns'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'),
                      ensure_ascii=False, separators=(',', ':'))
            out_rows.append(dict(map=mkey, fam='clo' if sl == 'clo' else 'uns', held=held, seed=s, scen=scen.SCEN_KO['clo' if sl == 'clo' else 'uns'], tags=res['expert'][i]['tags'],
                                 out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                                 turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
        print(sl, {n: [r['out'] for r in res[n]] for n in res}, flush=True)
    print('rerun mismatches vs final json:', mism_all)
    drivers = list(arms) + ['expert']
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=drivers, ckpts={k: CK.get(m, f'data/{m}.pt') for k, m in arms.items()},
               driver_ko={**{k: ko.get(k, f'학생 {m}') for k, m in arms.items()}, 'expert': '선생님'},
               maps=[dict(key=v[2], label=v[3], static=None) for v in SL.values()], scen=[scen.SCEN_KO['clo'], scen.SCEN_KO['uns']], rows=out_rows, rerun_mismatch=mism_all,
               note='cyc14: 방향 전환 뒤 일시정지 (최종 시드 960000–) + 4방향 일시정지 (961000–), x14 코드 — ' + ' / '.join(f"{k}={m}" for k, m in arms.items()) + ' / 선생님. 과실 충돌·일시정지 위반 있는 판 먼저.')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(out_rows))
