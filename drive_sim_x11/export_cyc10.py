"""cyc10 viewer export: turn-around episodes (clo, final seeds 920000..) driven by the fix arm, the control arm (same training seed) and the
expert (EXPERT_FIX10 set by the caller's env), one file per seed. Seeds: episodes where fix and control differ first, then both-ok.
python export_cyc10.py --new CKPT --new_name fix --ctl CKPT --eval data/eval_s/c10f_s0_final10.json --eval_ctl data/eval_s/c10c_s0_final10.json --n 9
Out: ../drive_sim_x/cyc10/data/ui_scen_final/ (viewer copy at http://127.0.0.1:8850/cyc10/index.html?cat=final; the original viewer is untouched)."""
import argparse, json, os, time
from multiprocessing import Pool
import scen
from scen_eval import run



def job(a):
    fam, seed, ck = a
    return run((fam, seed, True, True, ck)) if ck else run((fam, seed, True, True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', required=True); ap.add_argument('--new_name', default='fix'); ap.add_argument('--eval', required=True)
    ap.add_argument('--ctl', required=True); ap.add_argument('--eval_ctl', required=True)
    ap.add_argument('--n', type=int, default=8); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default='../drive_sim_x/cyc10/data/ui_scen_final')
    a = ap.parse_args()
    rows = json.load(open(a.eval, encoding='utf-8'))['sets']['scen_clo_test']['per_seed']
    rc = {r['seed']: r for r in json.load(open(a.eval_ctl, encoding='utf-8'))['sets']['scen_clo_test']['per_seed']}
    tr = [r for r in rows if (r.get('det') or {}).get('kind') == 'turnaround']
    fix_only = [r['seed'] for r in tr if r['out'] == 'ok' and rc[r['seed']]['out'] != 'ok']
    ctl_only = [r['seed'] for r in tr if r['out'] != 'ok' and rc[r['seed']]['out'] == 'ok']
    both = [r['seed'] for r in tr if r['out'] == 'ok' and rc[r['seed']]['out'] == 'ok']
    bad = [r['seed'] for r in tr if r['out'] != 'ok' and rc[r['seed']]['out'] != 'ok']
    seeds = (fix_only[:a.n // 3] + ctl_only[:2] + bad[:1]); seeds += both[:a.n - len(seeds)]
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for name, ck in ((a.new_name, a.new), ('ctl', a.ctl), ('expert', None)):
        with Pool(a.procs) as p:
            res[name] = p.map(job, [('clo', s, ck) for s in seeds], chunksize=1)
    out_rows = []
    for i, s in enumerate(seeds):
        drv = {n: res[n][i]['ep']['drivers']['expert'] for n in res}
        fn = f'{a.out}/ep_clo_h_{s}.json'
        json.dump(dict(map='clo_h', seed=s, scen=scen.SCEN_KO['clo'], static=res['expert'][i]['ep']['static'], drivers=drv), open(fn, 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        out_rows.append(dict(map='clo_h', fam='clo', held=True, seed=s, scen=scen.SCEN_KO['clo'], tags=res[a.new_name][i]['tags'],
                             out={n: res[n][i]['out'] for n in res}, file='data/ui_scen_final/' + os.path.basename(fn),
                             turns=res['expert'][i]['ep']['drivers']['expert']['turns'], label=res['expert'][i]['ep']['static']['label']))
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=[a.new_name, 'ctl', 'expert'], expert_fix10=scen.EXPERT_FIX10, ckpts=dict(fix=a.new, ctl=a.ctl),
               driver_ko={a.new_name: '학생 고친 군 (fix)', 'ctl': '학생 통제 군 (ctl)', 'expert': '선생님' + (' (부드러운 접근)' if scen.EXPERT_FIX10 else '')},
               maps=[dict(key='clo_h', label='막다른 길 방향 전환 · 최종 시험', static=None)], scen=[scen.SCEN_KO['clo']], rows=out_rows,
               note=f'cyc10: 막다른 길 방향 전환 판 (새 최종 시드 920000–199, x10 코드) — 고친 군 vs 통제 군 (같은 학습 시드) vs 선생님. 입력 {a.eval}, {a.eval_ctl}')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(out_rows), 'episodes', {n: [r['out'] for r in res[n]] for n in res})
