"""Stage 1: expert with vs without distractors (decisions.md 4). Writes logs/validity.md + logs/validity.json. Exit 1 if a rule fails."""
import json, os, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
FAMS = ['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen']
OLD = '../drive_sim_d1/data/eval_s/expert_evalr2.json'


def rows(fn):
    d = json.load(open(fn, encoding='utf-8'))
    return {(sl, r['seed']): dict(r, fam=v['family']) for sl, v in d['sets'].items() for r in v['per_seed']}, d


clean, dc = rows(OLD)
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), clean=OLD, clean_created=dc['created'], conds={})
md = [f'# ds1 타당성 점검 — 선생님, 방해물 있음 vs 없음 (같은 판)', '', f'작성 {out["created"]}. 깨끗한 판 = {OLD} (재현 확인 logs/repro.json).', '']
ok_all = True
for cond, sub in (('D-all', 'all'), ('D-car', 'third'), ('D-ped', 'third'), ('D-park', 'third'), ('D-obj', 'third')):
    fn = f'data/eval/expert_{cond}_{sub}.json'
    if not os.path.exists(fn):
        continue
    G, _ = rows(fn)
    keys = list(G)
    def rate(src, f=None, what='ok'):
        ks = [k for k in keys if f is None or G[k]['fam'] == f]
        return sum(src[k]['out'] == what for k in ks), len(ks)
    s_c, n = rate(clean); s_g, _ = rate(G)
    f_c, _ = rate(clean, what='fault'); f_g, _ = rate(G, what='fault')
    flips = sum(clean[k]['out'] != G[k]['out'] for k in keys)
    stp = sum(clean[k]['m'].get('steps') != G[k]['m'].get('steps') for k in keys)
    S = [G[k]['ds'] for k in keys if G[k].get('ds')]
    cf_n = sum(s['cf_n'] for s in S); cf_nz = sum(s['cf_n'] for s in S if s['cf_max'] > 0)   # upper bound: runs with any non-zero step
    cf_big = sum(s['cf_big'] for s in S); cf_max = max([s['cf_max'] for s in S] or [0])
    min_ego = min([s['min_ego_d'] for s in S] or [99]); steps = sum(s['steps'] for s in S)
    ov = sum(s['overlap_car'] for s in S); ovp = sum(s['overlap_ped'] for s in S)
    dropc = sum(s['drop_car'] for s in S); dropp = sum(s['drop_ped'] for s in S); dropo = sum(s['drop_obj'] for s in S)
    fam_tab = {}
    for f in FAMS:
        a, nf = rate(clean, f); b, _ = rate(G, f)
        if nf == 0:
            continue
        Sf = [G[k]['ds'] for k in keys if G[k]['fam'] == f and G[k].get('ds')]
        stf = sum(s['steps'] for s in Sf)
        fam_tab[f] = dict(n=nf, succ_clean=round(100 * a / nf, 2), succ_ds=round(100 * b / nf, 2), d_pp=round(100 * (b - a) / nf, 2),
                          fault_clean=rate(clean, f, 'fault')[0], fault_ds=rate(G, f, 'fault')[0],
                          seen_frac=round(sum(s['seen_steps'] for s in Sf) / max(1, stf), 3), seen_mean=round(sum(s['seen_sum'] for s in Sf) / max(1, stf), 2),
                          seen_by={t: round(sum(s['seen_by'][t] for s in Sf) / max(1, stf), 2) for t in ('car', 'ped', 'park', 'obj')},
                          placed=dict(park=round(sum(s['n_park'] for s in Sf) / len(Sf), 2), ped=round(sum(s['n_ped'] for s in Sf) / len(Sf), 2),
                                      obj=round(sum(s['n_obj'] for s in Sf) / len(Sf), 2), tails=round(sum(s['n_tails'] for s in Sf) / len(Sf), 2),
                                      car_spawned=round(sum(s['car_spawned'] for s in Sf) / len(Sf), 2)),
                          drop_car_steps=sum(s['drop_car'] for s in Sf), drop_ped_steps=sum(s['drop_ped'] for s in Sf), steps=stf)
    rules = {'success change <= 0.5 pp': abs(100 * (s_g - s_c) / n) <= 0.5,
             'family success change <= 1 pp': all(abs(v['d_pp']) <= 1.0 for v in fam_tab.values()),
             'fault change <= 3': abs(f_g - f_c) <= 3,
             'counterfactual zero >= 99.9 % steps': cf_n == 0 or (cf_n - cf_nz) / cf_n >= 0.999 or cf_max == 0,
             'min ghost-ego distance >= 4 m': min_ego >= 4.0,
             'ghost car overlap <= 1 % steps': ov / max(1, steps) <= 0.01}
    passed = all(rules.values()); ok_all &= passed
    out['conds'][cond] = dict(sub=sub, n=n, succ_clean=s_c, succ_ds=s_g, fault_clean=f_c, fault_ds=f_g, flips=flips, steps_diff=steps_diff if False else stp,
                              cf_steps=cf_n, cf_max=cf_max, cf_big=cf_big, min_ego_d=min_ego, overlap_car_steps=ov, overlap_ped_steps=ovp, steps=steps,
                              drop_car_steps=dropc, drop_ped_steps=dropp, drop_obj_steps=dropo, rules=rules, passed=passed, families=fam_tab)
    md += [f'## {cond} ({sub}, {n} 판) — {"통과" if passed else "**불통**"}', '',
           f'- 성공 {s_c} → {s_g} 판 ({100 * (s_g - s_c) / n:+.2f} pp), 과실 {f_c} → {f_g}, 결과 바뀐 판 {flips}, 스텝 수 바뀐 판 {stp}.',
           f'- 반사실 행동 차이: 비교한 스텝 {cf_n:,}, 최대 Δ {cf_max} m, Δmax>0.5 m 스텝 {cf_big}.',
           f'- 방해물–자차 최소 거리 {min_ego} m. 유령 차–진짜 차 3 m 안 스텝 {ov} / {steps:,} ({100 * ov / max(1, steps):.3f} %), 유령 사람 겹침 {ovp}.',
           f'- 학생 목록 넘침 (진짜가 밀려남) 스텝: 차 {dropc}, 사람 {dropp}, 물체 {dropo}.', '',
           '| 규칙 | 결과 |', '|---|---|'] + [f'| {k} | {"OK" if v else "FAIL"} |' for k, v in rules.items()] + ['',
           '| 가족 | 판 | 성공 깨끗 % | 성공 방해 % | Δ pp | 과실 깨끗→방해 | 보인 스텝 % | 평균 보인 수 (차/사람/주차/물체) | 놓은 수 (주차/사람/물체/꼬리/생성 차) | 넘침 스텝 차/사람 |',
           '|---|---|---|---|---|---|---|---|---|---|'] + \
          [f"| {f} | {v['n']} | {v['succ_clean']} | {v['succ_ds']} | {v['d_pp']:+} | {v['fault_clean']}→{v['fault_ds']} | {100 * v['seen_frac']:.1f} | "
           f"{v['seen_by']['car']}/{v['seen_by']['ped']}/{v['seen_by']['park']}/{v['seen_by']['obj']} | "
           f"{v['placed']['park']}/{v['placed']['ped']}/{v['placed']['obj']}/{v['placed']['tails']}/{v['placed']['car_spawned']} | {v['drop_car_steps']}/{v['drop_ped_steps']} |"
           for f, v in fam_tab.items()] + ['']
out['passed'] = ok_all
json.dump(out, open('logs/validity.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
open('logs/validity.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print('validity passed' if ok_all else 'validity FAILED')
sys.exit(0 if ok_all else 1)
