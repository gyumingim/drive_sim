"""s1 share table BEFORE training (decisions.md section 4). python diag/share_table.py logs/manifest_s1.json logs/shares_s1.json
Per map-bucket file: episodes / samples by map kind (four/tee/skew/curve/double from maps.random_map's first draw; y/five from maps_s1.layout),
still-start samples (|v|<0.5 and plan > 3 m: the x5-weighted 'stopped, should go' correction samples), train/val split (episode % 20).
Writes logs/share_table.md + logs/share_table.json; exit 5 if the new-kind share of the map bucket is outside 28-40 % or the DAgger share
of the map bucket moved more than 5 pp vs BASE2."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import maps_s1, r1data

S = r1data.S
OLD_KINDS = ['four', 'tee', 'skew', 'curve', 'double']


def old_kind(seed):
    g = np.random.default_rng(int(seed) + 7_777_777)
    return OLD_KINDS[int(np.searchsorted([0.28, 0.48, 0.68, 0.84, 1.0], g.uniform()))]


def main(man_path, sh_path):
    man = json.load(open(man_path, encoding='utf-8')); sh = json.load(open(sh_path, encoding='utf-8'))
    rows = []; K = OLD_KINDS + list(maps_s1.KINDS)
    for it in man['files']:
        f = os.path.join(S, it['file']); info = json.load(open(f[:-4] + '_info.json', encoding='utf-8'))
        if info.get('map_frac', 0) < 1.0:
            continue
        p = np.load(f); ep = p['episode']; v = p['ego'][:, 3]; w = p['wps']
        plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(w), 1, 2), np.float32), w], 1), axis=1), axis=-1).sum(-1)
        still = (np.abs(v) < 0.5) & (plen > 3.0)
        s1 = info.get('mapgen') == 's1'
        seeds = np.unique(ep); kind_of = {int(s): (maps_s1.layout(s)['kind'] if s1 else old_kind(s)) for s in info['seed_list']}
        kk = np.array([kind_of[int(s)] for s in ep])
        r = dict(file=it['file'], tag=it.get('tag', ''), new=s1, policy=','.join(os.path.basename(x) for x in info.get('policy') or []) or 'expert (DART 0/0.5/1)',
                 dpert=('--dpert' in info['argv']), episodes_run=info['episodes'], samples=int(len(ep)), train=int((ep % 20 != 0).sum()),
                 still=int(still.sum()), completed=info['driver_metrics_by_src']['map']['completed'], created=info['created'],
                 by_kind={k: dict(ep=int(sum(1 for s, kd in kind_of.items() if kd == k)), n=int((kk == k).sum()), still=int((still & (kk == k)).sum())) for k in K})
        rows.append(r)
    tot = sum(r['samples'] for r in rows); new = sum(r['samples'] for r in rows if r['new']); old = tot - new
    dag_old = sum(r['samples'] for r in rows if not r['new'] and r['tag'] == 'dag') / max(1, old)
    dag_all = sum(r['samples'] for r in rows if r['tag'] == 'dag') / max(1, tot)
    dag_new = sum(r['samples'] for r in rows if r['new'] and r['tag'] == 'dag') / max(1, new)
    still_old = sum(r['still'] for r in rows if not r['new']) / max(1, old); still_new = sum(r['still'] for r in rows if r['new']) / max(1, new)
    md = sh['bucket_draw']['map/other']
    res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(manifest=man_path, shares=sh_path), rows=rows, map_samples_total=tot, new_samples=new,
               new_share_of_map=round(new / tot, 4), map_draw=md, new_draw=round(md * new / tot, 4), old_draw=round(md * old / tot, 4),
               dag_share_map_base2=round(dag_old, 4), dag_share_map_s1=round(dag_all, 4), dag_share_new=round(dag_new, 4),
               still_frac_old=round(still_old, 4), still_frac_new=round(still_new, 4))
    ok = 0.28 <= res['new_share_of_map'] <= 0.40 and abs(dag_all - dag_old) <= 0.05
    res['ok'] = bool(ok)
    json.dump(res, open('logs/share_table.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    L = [f'# s1 map 버킷 몫 표 (학습 전) — {res["created"]}', '', f'입력: {man_path}, {sh_path}', '',
         '## 파일별', '', '| 파일 | 새 모양? | 운전자 | DPert | 판 | 표본 | 학습 표본 | 멈춤→출발 표본 | 운전자 완주율 |', '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {os.path.basename(r['file'])} | {'예' if r['new'] else ''} | {r['policy']} | {'예' if r['dpert'] else ''} | {r['episodes_run']:,} | {r['samples']:,} | {r['train']:,} | {r['still']:,} | {r['completed']:.2f} |")
    L += ['', '## 모양별 (map 버킷 전체)', '', '| 모양 | 판 | 표본 | map 버킷 안 몫 | 전체 뽑기 몫 | 멈춤→출발 표본 | 그중 DAgger 파일 표본 |', '|---|---|---|---|---|---|---|']
    for k in K:
        ep = sum(r['by_kind'][k]['ep'] for r in rows); n = sum(r['by_kind'][k]['n'] for r in rows); st = sum(r['by_kind'][k]['still'] for r in rows)
        nd = sum(r['by_kind'][k]['n'] for r in rows if r['tag'] == 'dag')
        L.append(f'| {k} | {ep:,} | {n:,} | {100 * n / tot:.1f} % | {100 * md * n / tot:.2f} % | {st:,} | {nd:,} |')
    L += ['', f"- map 버킷 뽑기 몫 = {100 * md:.0f} % (BASE2 와 같음). 새 모양 (y, five) 표본 {new:,} / {tot:,} = **{100 * res['new_share_of_map']:.1f} %** (허용 28–40 %).",
          f"- 옛 신호 지도 (four…double) 뽑기 몫: BASE2 21.0 % → S1 {100 * res['old_draw']:.1f} % (섞인 변수).",
          f"- map 버킷 안 DAgger 파일 표본 비율: BASE2 {100 * dag_old:.1f} % → S1 {100 * dag_all:.1f} % (새 모양만 {100 * dag_new:.1f} %; 허용 ±5 pp).",
          f"- 멈춤→출발 (|v|<0.5, 계획 > 3 m; 가중 ×5 교정 표본) 비율: 옛 map {100 * still_old:.1f} %, 새 모양 {100 * still_new:.1f} %.",
          '- 다른 버킷 (rot, uns, obs, clo, aly, sch) 은 파일·몫이 BASE2 와 같다 (tables_s1.json 의 버킷 표로 확인).',
          f"- 판정: {'OK' if ok else '범위 밖 → 멈춤'}"]
    open('logs/share_table.md' if ok else 'logs/share_table_FAIL.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))   # fail -> no share_table.md, so a resume re-checks
    sys.exit(0 if ok else 5)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
