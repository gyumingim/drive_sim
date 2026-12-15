"""e1 STEP 3: old expert (flags off) vs fixed expert (adopted flags on), EVAL-R1 + INT-2, paired exact McNemar per family.
Rule (decisions.md, written before measuring): R1 no family success drop > 0.5 pp; R2 no family significantly worse (p < 0.1);
R3 timeouts AND at-fault totals both drop (each suite). Also checks old-expert(e1 code) == rl2 expert json (reproduction).
python regress_e1.py OLDNAME NEWNAME -> logs/regress_e1.md, data/eval_s/regress_e1.json"""
import json, sys, time, math
from math import comb


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)


def load(n, su):
    return json.load(open(f'data/eval_s/{n}_{su}.json', encoding='utf-8'))


FAM = dict(evalr1=['obs', 'uns', 'rot', 'clo', 'aly', 'sch', 'sig', 'unseen'], int2=['uns', 'y5'])

if __name__ == '__main__':
    old, new = sys.argv[1], sys.argv[2]
    rep = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), old=old, new=new, suites={})
    md = [f'# e1 회귀: 옛 선생님 `{old}` vs 고친 선생님 `{new}` ({rep["created"]})', '']
    ok_all = True
    for su in ('evalr1', 'int2'):
        A, B = load(old, su), load(new, su)
        ref = json.load(open(f'../drive_sim_rl2/data/eval_s/expert_{su}.json', encoding='utf-8'))
        repro = sum(1 for sl in ref['sets'] for r, q in zip(ref['sets'][sl]['per_seed'], A['sets'][sl]['per_seed']) if r['seed'] == q['seed'] and r['out'] != q['out'])
        rows = {}
        for sl, d in A['sets'].items():
            fam = d['family']
            for r, q in zip(d['per_seed'], B['sets'][sl]['per_seed']):
                assert r['seed'] == q['seed']
                rows.setdefault(fam, []).append((r['out'], q['out']))
        tab = []; tot = dict(to_old=0, to_new=0, f_old=0, f_new=0)
        for fam in FAM[su]:
            pr = rows[fam]; n = len(pr)
            so = sum(a == 'ok' for a, _ in pr); sn = sum(b == 'ok' for _, b in pr)
            worse = sum(a == 'ok' and b != 'ok' for a, b in pr); better = sum(a != 'ok' and b == 'ok' for a, b in pr)
            fw = sum(a != 'fault' and b == 'fault' for a, b in pr); fb = sum(a == 'fault' and b != 'fault' for a, b in pr)
            p = mcnemar(worse, better); pf = mcnemar(fw, fb)
            d = dict(family=fam, n=n, succ_old=round(100 * so / n, 2), succ_new=round(100 * sn / n, 2), d_pp=round(100 * (sn - so) / n, 2),
                     fault_old=sum(a == 'fault' for a, _ in pr), fault_new=sum(b == 'fault' for _, b in pr),
                     to_old=sum(a == 'timeout' for a, _ in pr), to_new=sum(b == 'timeout' for _, b in pr),
                     unav_old=sum(a == 'unavoid' for a, _ in pr), unav_new=sum(b == 'unavoid' for _, b in pr),
                     worse=worse, better=better, p=round(p, 4), fault_worse=fw, fault_better=fb, p_fault=round(pf, 4))
            d['R1'] = d['d_pp'] >= -0.5
            d['R2'] = not (worse > better and p < 0.1) and not (fw > fb and pf < 0.1)
            tab.append(d)
            tot['to_old'] += d['to_old']; tot['to_new'] += d['to_new']; tot['f_old'] += d['fault_old']; tot['f_new'] += d['fault_new']
        R3 = tot['to_new'] < tot['to_old'] and tot['f_new'] < tot['f_old']
        passed = all(x['R1'] and x['R2'] for x in tab) and R3
        ok_all &= passed
        rep['suites'][su] = dict(table=tab, totals=tot, R3=R3, passed=passed, repro_mismatch_vs_rl2=repro)
        md += [f'## {su} (옛 선생님 재현 불일치 {repro} 판)', '',
               '| 계열 | 판 | 성공 옛→새 (pp) | 과실 옛→새 | 시간초과 옛→새 | 피할 수 없음 옛→새 | 나빠짐/좋아짐 (p) | 과실 생김/없어짐 (p) | R1 | R2 |', '|---|---|---|---|---|---|---|---|---|---|']
        for x in tab:
            md.append(f"| {x['family']} | {x['n']} | {x['succ_old']} → {x['succ_new']} ({x['d_pp']:+}) | {x['fault_old']} → {x['fault_new']} | {x['to_old']} → {x['to_new']} | "
                      f"{x['unav_old']} → {x['unav_new']} | {x['worse']}/{x['better']} ({x['p']}) | {x['fault_worse']}/{x['fault_better']} ({x['p_fault']}) | "
                      f"{'통과' if x['R1'] else '불통'} | {'통과' if x['R2'] else '불통'} |")
        md += ['', f"- 합: 시간 초과 {tot['to_old']} → {tot['to_new']}, 과실 {tot['f_old']} → {tot['f_new']} → R3 {'통과' if R3 else '불통'}", '']
    rep['passed'] = ok_all
    md.append(f"**판정: {'통과' if ok_all else '불통'}**")
    json.dump(rep, open('data/eval_s/regress_e1.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    open('logs/regress_e1.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))
