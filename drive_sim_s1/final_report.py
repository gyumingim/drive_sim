"""Final results: python final_report.py ADOPT_NAME [ADOPT_NIGHT_JSON]
reads data/eval_s/{expert,s1,s2,ADOPT}_final.json (seeds 900100..299), fixed suites from ../drive_sim_x/data/eval_s/{s1,s2}.json
(+ ADOPT_NIGHT_JSON if the adopted model is not s2); writes ../drive_sim/night/final_results.json + final_summary.md."""
import json, sys, time, math
from collections import Counter
FAM = ['rot', 'uns', 'obs', 'clo', 'aly', 'sch']
KO = dict(rot='회전교차로', uns='무신호 교차로', obs='장애물 회피', clo='도로 통제·막다른 길', aly='골목 튀어나옴', sch='어린이 보호구역')
POS = dict(rot='외삽 (차로폭 3.25 < 학습 3.4–3.8)', uns='외삽 (차로폭·비틀림·건물 이격·무례 비율 모두 학습 범위 밖)',
           obs='보간 (s2 부터 학습 범위가 시험값을 감쌈, 좁은 제외 띠만)', clo='보간 (s2 부터; 단 굽은 각 75° 는 학습 45–65 | 85–100 사이 20° 빈 구간)',
           aly='외삽 (골목폭·출현 거리·속도 밖)', sch='외삽 (출현 거리·속도·차로폭 밖)')
import os
adopt = sys.argv[1]; night_adopt = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
INFO = [x for x in os.environ.get('INFO', '').split(',') if x]   # extra models shown for information only (not adopted)
L = lambda n: json.load(open(f'data/eval_s/{n}_final.json', encoding='utf-8'))['sets']
models = ['expert', 's1', 's2'] + ([adopt] if adopt not in ('s2',) else []) + [m for m in INFO if m != adopt]
E = {m: L(m) for m in models}


def mcnemar(a, b):   # exact two-sided, a/b = discordant counts
    n = a + b
    if n == 0: return 1.0
    k = min(a, b); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def fam_row(m, f):
    s = E[m][f'scen_{f}_test']; sm = s['summary']; ps = s['per_seed']; n = sm['n']; c = Counter(r['out'] for r in ps)
    row = dict(n=n, ok=c['ok'], fault=c['fault'], unavoid=c['unavoid'], timeout=c['timeout'], red=c['red'], off=c['off'])
    if f == 'clo':
        row['reroute'] = sm.get('reroute'); row['turnaround'] = sm.get('turnaround')
        t = [r for r in ps if (r.get('det') or {}).get('kind') == 'turnaround']
        row['turn_done_then_fail_red'] = sum(1 for r in t if r['out'] == 'red')
    if f == 'obs':
        row['fail_under'] = sum(1 for r in ps if (r.get('det') or {}).get('cause') == 'under' and r['out'] != 'ok')
    return row


def paired(a, b, f):
    A = {r['seed']: r['out'] == 'ok' for r in E[a][f'scen_{f}_test']['per_seed']}; B = {r['seed']: r['out'] == 'ok' for r in E[b][f'scen_{f}_test']['per_seed']}
    ao = sum(1 for k in A if A[k] and not B[k]); bo = sum(1 for k in A if B[k] and not A[k])
    return dict(only_a=ao, only_b=bo, p=round(mcnemar(ao, bo), 4))


res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seeds='900100..900299 (200 per family, never used before)', adopted=adopt,
           scen={m: {f: fam_row(m, f) for f in FAM} for m in models},
           paired={f'{a}_vs_{b}': {f: paired(a, b, f) for f in FAM} for a, b in ([('s2', 's1')] + ([(adopt, 's2')] if adopt != 's2' else []) + [(m, 's2') for m in INFO if m != adopt])})
NX = {m: json.load(open(f'../drive_sim_x/data/eval_s/{m}.json', encoding='utf-8'))['sets'] for m in ('s1', 's2')}
if night_adopt: NX[adopt] = json.load(open(night_adopt, encoding='utf-8'))['sets']
for m in INFO:
    if os.path.exists(f'data/eval_s/{m}.json'): NX[m] = json.load(open(f'data/eval_s/{m}.json', encoding='utf-8'))['sets']
SETS = ['orig', 'tee', 'skew', 'narrow', 'double', 'curve', 'pers', 'persbig']
res['fixed'] = {m: {k: {x: NX[m][k]['summary'].get(x) for x in ('n', 'success', 'completed', 'coll_fault', 'r4_success', 'vs_r4_fail')} for k in SETS if k in NX[m]} for m in NX}
json.dump(res, open('../drive_sim/night/final_results.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

o = []
o.append(f'# 오늘 밤 최종 결과 (자동 생성 {res["created"]})\n')
o.append(f'**채택 모델: {adopt}.** 최종 시험 = 한 번도 안 본 시드 900100–900299, 계열당 200 판 (전문가·학생 같은 시드). '
         '900000–099 는 진단·관문에 쓴 개발 세트라 여기 숫자에 안 씀. 학습 1 회·시드 1 개.\n')
o.append('## 1. 특수 상황 성공률 (최종 시드, 200 판)\n')
o.append('| 계열 | 시험 위치 | ' + ' | '.join(models) + ' |'); o.append('|---|---|' + '---|' * len(models))
for f in FAM:
    o.append(f'| {KO[f]} | {POS[f]} | ' + ' | '.join(f"{res['scen'][m][f]['ok']}/{res['scen'][m][f]['n']}" for m in models) + ' |')
o.append('\n## 2. 실패 내역 (과실 충돌 / 피할 수 없는 충돌 / 시간 초과 / 일시정지 위반)\n')
o.append('| 계열 | ' + ' | '.join(models) + ' |'); o.append('|---|' + '---|' * len(models))
for f in FAM:
    o.append(f'| {KO[f]} | ' + ' | '.join(f"{r['fault']}/{r['unavoid']}/{r['timeout']}/{r['red']}" for r in (res['scen'][m][f] for m in models)) + ' |')
o.append('\n- 막다른 길: ' + '; '.join(f"{m} 재탐색 {res['scen'][m]['clo']['reroute']}, 방향 전환 {res['scen'][m]['clo']['turnaround']} (전환 뒤 일시정지 위반 {res['scen'][m]['clo']['turn_done_then_fail_red']})" for m in models))
o.append('- 장애물 덜 비킴 실패: ' + ', '.join(f"{m} {res['scen'][m]['obs']['fail_under']}" for m in models))
o.append('\n## 3. 짝 비교 (같은 시드, exact McNemar 양측: A 만 성공 / B 만 성공, p)\n')
for k, v in res['paired'].items():
    o.append(f'- **{k}**: ' + '; '.join(f"{KO[f]} {v[f]['only_a']}/{v[f]['only_b']} (p={v[f]['p'] if v[f]['p'] >= 1e-4 else '<0.0001'})" for f in FAM))
o.append('\n## 4. 고정 세트 (원래 교차로 맵, 시드 1e5–5e5; r4 = 옛 인터페이스 기준 모델)\n')
o.append('| 세트 | r4 성공 | ' + ' | '.join(f'{m} 성공 / 과실' for m in NX) + ' |'); o.append('|---|---|' + '---|' * len(NX))
for k in SETS:
    r4 = NX['s2'][k]['summary'].get('r4_success')
    o.append(f'| {k} | {r4:.3f} | ' + ' | '.join(f"{NX[m][k]['summary']['success']:.3f} / {NX[m][k]['summary']['coll_fault']:.3f}" if k in NX[m] else '–' for m in NX) + ' |')
o.append('\n- 성공률은 8 세트 모두 s2 ≥ r4 이지만 유의하지 않음 (persbig 실패 짝 s2 만 12 / r4 만 20, p≈.22). 과실 충돌은 r4 와 구별 안 됨 (persbig 17 vs 14, 짝 8/5, p=.58). 고정 세트는 관문에 쓴 세트라 홀드아웃 아님.')
if INFO:
    o.append('\n## 4b. 참고 모델 s6_iter2 를 채택하지 않은 이유\n')
    o += ['- s6_iter2 (s2 + 정지 완료 비트, 마지막 사이클 2 회차) 는 dev 관문에서 막다른 길 자차 과실 충돌 5 (기준 1 이하) 와 persbig 과실 충돌 2.4 % (기준 2.2 % 이하) 로 실패했다.',
          '- 최종 시드에서는 무신호·장애물이 s2 보다 확실히 좋다 (3 절 짝 비교). 그러나 막다른 길 과실 충돌이 0 → 31 건 (방향 전환 중) 이고 persbig 과실 충돌도 1.7 → 2.4 % 라 안전 기준상 채택하지 않는다.',
          '- 최종 시드 결과를 보고 채택을 바꾸면 최종 시험이 선택에 쓰여 깨끗한 시험이 아니게 된다. 규칙대로 관문 결과 (s2 유지) 를 따른다.',
          '- 다음 단계 후보: s6_iter2 에 방향 전환 표본 (사이클 5 의 고친 라벨) 을 다시 넣어 막다른 길 충돌을 없애기. 비트를 넣은 s6_iter2 에서 최종 일시정지 위반이 29 → 6 으로 줄었음. 단 비트 외에 uns 전용 자료·DAgger·모호 표본 제외·방향 전환 가중 0·nav 입력이 같이 바뀌었고 학습 1 회라 비트 단독 효과는 분리 안 됨.']
o.append('\n## 5. 섞인 변수·가정 (읽을 때 주의)\n')
o += ['- 학습은 모델마다 1 회, 학습 시드 1 개. 체크포인트 사이 흔들림이 50 판 중 약 10 판 → 5–10 점 차이는 잡음일 수 있음.',
      '- 장애물·막다른 길: s2 에서 학습 범위를 시험값을 감싸도록 넓힘 (시험값을 본 뒤 결정) → 이 두 계열은 일반화가 아니라 "분포 안 성능". 나머지 4 계열은 외삽.',
      '- s2 는 사이클 3 에서 범위 확대·MAX_OBJ 24→40·가중치·새 자료 비율·s1 시작이 동시에 바뀜 (MAX_OBJ 는 효과 없음을 따로 확인).',
      '- 장애물 맵에 우회 차로 토큰 (사이클 4) 이 있는 코드로 평가: s2 는 재학습 없이 dev 장애물 27→41 로 오름. 최종 수치도 이 코드 기준.',
      '- 막다른 길: 사이클 5 에서 고친 것은 전문가 방향 전환 계획기 (연석 안쪽 자세 복구). 학생은 여전히 못 함 (s2 0/101). s4_iter1 은 dev 에서 전환 13/21 을 끝냈지만 모두 그 뒤 일시정지 위반 → 성공 0. 계획기 수정·nav 토큰·넘겨주기 규칙·옛 표본 제외를 한꺼번에 바꿔 원인 분리 안 됨.',
      '- 절차 차이: 전문가·s1·s2 최종 평가 (03:56–04:35) 동안 s6 학습·관문이 아직 진행 중이었음 (계획은 학습이 끝난 뒤 한 번). s2 는 00:33 에 동결, 관문 규칙은 03:33 이후 그대로, s6 는 규칙대로 탈락 → s2 숫자는 오염 없음.',
      '- 이전 밤 주장 정정: 전문가 vs r4 과실 충돌 (1000 판 7 vs 14) 은 p=.12 로 유의하지 않음 → 2 배라고 하지 않음.',
      '- 일시정지 위반 (red) 은 신호 위반이 아니라 "정지선 앞 1 초 완전 정지" 규칙 위반.',
      '- 관문은 dev 세트 (900050–099 + uns 900000–049) 로 판정 → 채택 모델의 dev 점수는 선택 편향이 있음. 그래서 최종 표는 새 시드만 사용.',
      '- s4·s5·s6 계열에서 장애물 dev 점수가 회차마다 22 ↔ 44 로 크게 흔들림 (손실 몫은 정상). 원인 진단 못 함.',
      '- s1·s2 도 사이클 4 이후 코드 (장애물 우회 차로 토큰) 로 최종 평가함 → s1 장애물 점수도 이 토큰의 도움을 받았을 수 있음.',
      '- 무신호 교차로의 전문가 천장은 81 % (시간 초과 28 판 = 틈을 못 찾음), 회전교차로 95 %, 장애물 90 %.']
o.append('\n## 6. 장면 보기\n')
o.append('http://127.0.0.1:8850/index.html?cat=final — 최종 시드에서 채택 모델의 실패·성공 장면 (같은 시드 선생님 주행 포함, 위쪽에서 운전자 전환).')
open('../drive_sim/night/final_summary.md', 'w', encoding='utf-8').write('\n'.join(o) + '\n')
print('\n'.join(o))
