"""cyc9 final comparison (x9 code; new seeds 910000..910199 or old 900100..299): python final_cmp8.py NEW_FINAL.json[,NEW2_FINAL.json] REF_FINAL.json [NEW_NIGHT.json REF_NIGHT.json] > out.md
Scenario families on seeds 900100..299 (200 / family): success, failure breakdown, turn-around split, paired exact McNemar.
Writes the same numbers as JSON next to the first NEW file (<name>_cmp.json) with creation time and inputs."""
import json, sys, math, time
from collections import Counter
FAM = ['rot', 'uns', 'obs', 'clo', 'aly', 'sch']


def mcnemar(a, b):
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def S(f):
    return json.load(open(f, encoding='utf-8'))['sets']


news = sys.argv[1].split(','); ref = S(sys.argv[2])
nightN = S(sys.argv[3]) if len(sys.argv) > 3 else None; nightR = S(sys.argv[4]) if len(sys.argv) > 4 else None
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=sys.argv[1:], fam={}, night={})
lines = []
for nf in news:
    N = S(nf); nm = nf.split('/')[-1].replace('.json', '')
    lines.append(f'### {nm} vs {sys.argv[2].split("/")[-1]}\n')
    lines.append('| 계열 | 성공 new / ref | new 만 / ref 만 성공 (p) | 과실 충돌 new / ref | 시간 초과 new / ref | 일시정지 위반 new / ref | 비고 |')
    lines.append('|---|---|---|---|---|---|---|')
    for f in FAM:
        k = f'scen_{f}_test'
        if k not in N or k not in ref:
            continue
        a = {r['seed']: r for r in N[k]['per_seed']}; b = {r['seed']: r for r in ref[k]['per_seed']}
        common = sorted(set(a) & set(b))
        ca = Counter(a[s]['out'] for s in common); cb = Counter(b[s]['out'] for s in common)
        oa = sum(a[s]['out'] == 'ok' and b[s]['out'] != 'ok' for s in common); ob = sum(b[s]['out'] == 'ok' and a[s]['out'] != 'ok' for s in common)
        note = ''
        if f == 'clo':
            ta = [s for s in common if (a[s].get('det') or {}).get('kind') == 'turnaround']
            note = (f"방향 전환 {sum(a[s]['out'] == 'ok' for s in ta)}/{len(ta)} vs {sum(b[s]['out'] == 'ok' for s in ta)}/{len(ta)}; 방호벽·연석 접촉 {sum(a[s]['m'].get('collision_obj', 0) > 0 for s in common)} vs {sum(b[s]['m'].get('collision_obj', 0) > 0 for s in common)}; 전환 뒤 일시정지 위반 {sum(a[s]['out'] == 'red' for s in ta)} vs {sum(b[s]['out'] == 'red' for s in ta)}; "
                    f"재탐색 {N[k]['summary'].get('reroute')} vs {ref[k]['summary'].get('reroute')}; 전환 판 실패 new {dict(Counter(a[s]['out'] for s in ta))}")
        if f == 'obs':
            note = f"덜 비킴 {sum((a[s].get('det') or {}).get('cause') == 'under' and a[s]['out'] != 'ok' for s in common)} vs {sum((b[s].get('det') or {}).get('cause') == 'under' and b[s]['out'] != 'ok' for s in common)}"
        p = mcnemar(oa, ob)
        out['fam'].setdefault(nm, {})[f] = dict(n=len(common), ok=ca['ok'], ok_ref=cb['ok'], only_new=oa, only_ref=ob, p=round(p, 4), fault=ca['fault'], fault_ref=cb['fault'],
                                               timeout=ca['timeout'], timeout_ref=cb['timeout'], red=ca['red'], red_ref=cb['red'], unavoid=ca['unavoid'], off=ca['off'], note=note,
                                               contact=sum(a[s]['m'].get('collision_obj', 0) > 0 for s in common), contact_ref=sum(b[s]['m'].get('collision_obj', 0) > 0 for s in common))
        lines.append(f"| {f} | {ca['ok']} / {cb['ok']} (/{len(common)}) | {oa} / {ob} (p={p:.4f}) | {ca['fault']} / {cb['fault']} | {ca['timeout']} / {cb['timeout']} | {ca['red']} / {cb['red']} | {note} |")
    lines.append('')
if nightN and nightR:
    lines.append('| 고정 세트 | 성공 new / ref | 과실 충돌 new / ref (n) |'); lines.append('|---|---|---|')
    for k in ('orig', 'tee', 'skew', 'narrow', 'double', 'curve', 'pers', 'persbig'):
        if k in nightN and k in nightR:
            a, b = nightN[k]['summary'], nightR[k]['summary']
            out['night'][k] = dict(success=a['success'], success_ref=b['success'], fault=round(a['coll_fault'] * a['n']), fault_ref=round(b['coll_fault'] * b['n']), n=a['n'])
            lines.append(f"| {k} | {a['success']:.3f} / {b['success']:.3f} | {round(a['coll_fault'] * a['n'])} / {round(b['coll_fault'] * b['n'])} ({a['n']}) |")
print('\n'.join(lines))
json.dump(out, open(news[0].replace('.json', '_cmp.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
