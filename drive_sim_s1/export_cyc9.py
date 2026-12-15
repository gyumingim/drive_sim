"""cyc9 viewer export: turn-around episodes (clo, final seeds) driven by s7 (before), s8 (after) and the expert, one file per seed.
python export_cyc9.py --new CKPT --new_name s8 --eval data/eval_s/s8_final9.json --n 9
Out: ../drive_sim_x/cyc9/data/ui_scen_final/ (viewer copy at http://127.0.0.1:8850/cyc9/index.html?cat=final; the original viewer is untouched)."""
import argparse, json, os, time
from multiprocessing import Pool
import scen
from scen_eval import run

S2 = '../drive_sim_x8/data/student_s7.pt'   # cyc9: before = s7


def job(a):
    fam, seed, ck = a
    return run((fam, seed, True, True, ck)) if ck else run((fam, seed, True, True))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', required=True); ap.add_argument('--new_name', default='s7'); ap.add_argument('--eval', required=True)
    ap.add_argument('--n', type=int, default=8); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default='../drive_sim_x/cyc9/data/ui_scen_final')
    a = ap.parse_args()
    rows = json.load(open(a.eval, encoding='utf-8'))['sets']['scen_clo_test']['per_seed']
    tr = [r for r in rows if (r.get('det') or {}).get('kind') == 'turnaround']
    ok = [r['seed'] for r in tr if r['out'] == 'ok']; bad = [r['seed'] for r in tr if r['out'] != 'ok']
    seeds = ok[:a.n - min(len(bad), a.n // 3)] + bad[:a.n // 3]
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for name, ck in ((a.new_name, a.new), ('s7', S2), ('expert', None)):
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
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=[a.new_name, 's7', 'expert'],
               driver_ko={a.new_name: f'학생 {a.new_name} (후)', 's7': '학생 s7 (전)', 'expert': '선생님'},
               maps=[dict(key='clo_h', label='막다른 길 방향 전환 · 최종 시험', static=None)], scen=[scen.SCEN_KO['clo']], rows=out_rows,
               note=f'cyc9: 막다른 길 방향 전환 판 (새 최종 시드 910000–199, x9 코드) — 학생 s7 (전) vs {a.new_name} (후) vs 선생님. 입력 {a.eval}')
    json.dump(cat, open(f'{a.out}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(out_rows), 'episodes', {n: [r['out'] for r in res[n]] for n in res})
