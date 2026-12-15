"""e1 viewer: expert BEFORE (flags off) vs AFTER (adopted e1 flags on) on diagnosed failure cases of EVAL-R1 / INT-2 (up to 4 per cause).
Out ../drive_sim_x/e1/ (index.html, app.js from rl1) -> http://127.0.0.1:8850/e1/index.html?cat=final . Mismatch vs the eval jsons reported."""
import json, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np
import sim, scen, scen_eval, sets_e1, evalr1, evalint2

NIGHT_DIR = evalr1.NIGHT_DIR
OUT = '../drive_sim_x/e1/data/ui_scen_final'
SL = {s[0]: s for s in evalr1.SLICES + evalint2.SLICES}


def set_flags(on):
    import maps
    for f in sets_e1.FLAGS:
        for mod in (scen, maps):
            if hasattr(mod, f):
                setattr(mod, f, on)


def _init():
    sys.path.insert(0, NIGHT_DIR)
    import unseen; unseen.register()


def job(a):
    sl, seed, on = a
    _, fam, kind, what, s0, n, held, ctrl = SL[sl]
    set_flags(on)
    if kind == 'scen':
        scen.UNS_CTRL13 = ctrl
        try:
            r = scen_eval.run((what, seed, held, True))
        finally:
            scen.UNS_CTRL13 = ''
        return dict(out=r['out'], static=r['ep']['static'], drv=r['ep']['drivers']['expert'], tags=r['tags'])
    import eval_maps, night_eval
    r = eval_maps.run((what, seed, 'expert', None, True, 1))
    ep = r['ep']; marks = []
    for ev in ep['events']:
        lab = {'collision_car': '충돌', 'collision_ped': '보행자 충돌', 'red': '신호 위반', 'off_route': '경로 이탈'}.get(ev['type'], ev['type'])
        if ev.get('fault') is not None:
            lab += ' (자차 과실)' if ev['fault'] else ' (피할 수 없음)'
        marks.append(dict(t=ev['t'], kind='bad', label=lab))
    m = {k: (float(r['m'][k]) if k in r['m'] else None) for k in night_eval.KEEP}
    drv = dict(metrics=r['m'], events=ep['events'], goal=ep['goal'], frames=ep['frames'], marks=marks, turns=[ep['turn']])
    return dict(out=night_eval.outcome(m), static=None, drv=drv, tags=r['tags'])


if __name__ == '__main__':
    _init()
    import eval_maps, maps
    causes = json.load(open('diag/e1_causes.json', encoding='utf-8'))
    newj = {su: json.load(open(f'data/eval_s/exp_new_{su}.json', encoding='utf-8')) for su in ('evalr1', 'int2')}
    oldj = {su: json.load(open(f'data/eval_s/exp_old_{su}.json', encoding='utf-8')) for su in ('evalr1', 'int2')}
    look = {}
    for su in newj:
        for sl, d in newj[su]['sets'].items():
            for r, q in zip(oldj[su]['sets'][sl]['per_seed'], d['per_seed']):
                look[(sl, r['seed'])] = (r['out'], q['out'])
    import csv
    rows = list(csv.DictReader(open('diag/e1_cause_table.csv', encoding='utf-8')))
    pick = []
    for cz in sorted({r['cause'] for r in rows}):
        rr = [r for r in rows if r['cause'] == cz]
        fixed = [r for r in rr if look[(r['slice'], int(r['seed']))][1] == 'ok']
        rest = [r for r in rr if r not in fixed]
        pick += [(cz, r) for r in (fixed[:3] + rest[:1])[:4]]
    jobs = [(r['slice'], int(r['seed']), on) for _, r in pick for on in (False, True)]
    with Pool(4, initializer=_init) as p:
        res = p.map(job, jobs, chunksize=1)
    vdir = os.path.dirname(os.path.dirname(OUT)); os.makedirs(OUT, exist_ok=True)
    for fn in ('index.html', 'app.js'):
        shutil.copy(f'../drive_sim_x/rl1/{fn}', f'{vdir}/{fn}')
    if not os.path.exists(f'{vdir}/vendor'):
        shutil.copytree('../drive_sim_x/rl1/vendor' if os.path.exists('../drive_sim_x/rl1/vendor') else '../drive_sim_x/cyc15/vendor', f'{vdir}/vendor')
    CZ_KO = dict(sim_ped_squeeze='보행자가 서 있는 차를 뚫고 지나감 (시뮬)', npc_gridlock='NPC 끼리 교차로 안에서 엉킴 (시뮬)', zone_multi='여러 차가 동시에 막음',
                 deadlock_mutual_yield='서로 양보 교착 (선생님)', y5_no_yield_rule='Y·5갈래 양보 규칙 없음', rude_violator='규칙 위반 차 과실 판정 (채점)',
                 equal_prio_stop_rule='같은 우선순위 일시정지 규칙 없음', time_budget='시간 예산 부족 (채점)', hit_while_stopped='서 있다 받힘 (정상)',
                 gap_or_contact_other='틈 판단·접촉 (미해결)', vis_wait='시야 대기 (미해결)', ped_wait='보행자 대기', maneuver_stuck='방향 전환 막힘', other='기타')
    out_rows, mism = [], []
    mp_keys = {}
    for i, (cz, r) in enumerate(pick):
        a, b = res[2 * i], res[2 * i + 1]
        sl, seed = r['slice'], int(r['seed'])
        exp = look[(sl, seed)]
        if (a['out'], b['out']) != exp:
            mism.append([sl, seed, exp, (a['out'], b['out'])])
        kind = SL[sl][2]; what = SL[sl][3]
        key = f'e1_{what}' if kind == 'scen' else what
        if key not in mp_keys:
            mp_keys[key] = dict(key=key, label=(scen.SCEN_KO.get(what, what) if kind == 'scen' else maps.MAPS[what].label),
                                static=None if kind == 'scen' else eval_maps.gmap_static(maps.MAPS[what]))
        fn = f'{OUT}/ep_{sl}_{seed}.json'
        json.dump(dict(map=key, seed=seed, scen=key, static=a['static'], drivers=dict(old=a['drv'], new=b['drv'])), open(fn, 'w', encoding='utf-8'),
                  ensure_ascii=False, separators=(',', ':'))
        out_rows.append(dict(map=key, fam=SL[sl][1], seed=seed, scen=CZ_KO.get(cz, cz), tags=[CZ_KO.get(cz, cz)] + (a['tags'] or []) + [sl],
                             out=dict(old=a['out'], new=b['out']), file='data/ui_scen_final/' + os.path.basename(fn), turns=b['drv']['turns'],
                             label=(a['static'] or {}).get('label', mp_keys[key]['label'])))
    cat = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), drivers=['old', 'new'], driver_ko={'old': '선생님 (고치기 전)', 'new': '선생님 (고친 뒤)'},
               maps=list(mp_keys.values()), scen=sorted({r['scen'] for r in out_rows}), rows=out_rows, rerun_mismatch=mism,
               inputs=['diag/e1_cause_table.csv', 'data/eval_s/exp_old_*.json', 'data/eval_s/exp_new_*.json'],
               note='e1: 진단한 선생님 실패 판 — 원인별 최대 4 판 (고쳐진 판 먼저). old = 깃발 끔, new = e1 깃발 켬.')
    json.dump(cat, open(f'{OUT}/catalog.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('exported', len(out_rows), 'mismatch', mism)
