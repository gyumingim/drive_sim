"""Morning report: python report_html.py -> ../drive_sim/night/report.html (from final_results.json)."""
import json, time
R = json.load(open('../drive_sim/night/final_results.json', encoding='utf-8'))
FAM = ['rot', 'uns', 'obs', 'clo', 'aly', 'sch']
KO = dict(rot='회전교차로', uns='무신호 교차로', obs='장애물 피하기', clo='도로 통제·막다른 길', aly='골목 튀어나옴', sch='어린이 보호구역')
POS = dict(rot='외삽', uns='외삽', obs='보간', clo='보간*', aly='외삽', sch='외삽')
M = [('expert', '선생님 (규칙)', '#9aa5b1'), ('s1', 's1', '#c9b28f'), ('s2', 's2 (채택)', '#2f6fde'), ('s6_iter2', 's6_iter2 (참고·채택 안 함)', '#e0a43a')]
S = R['scen']


def bars():
    W, rowh, bh, x0 = 760, 92, 17, 170; sc = (W - x0 - 60) / 200
    h = rowh * len(FAM) + 20; o = [f'<svg viewBox="0 0 {W} {h}" width="100%" role="img" aria-label="계열별 성공 수">']
    for i, f in enumerate(FAM):
        y = 10 + i * rowh
        o.append(f'<text x="0" y="{y + 30}" class="fl">{KO[f]}</text><text x="0" y="{y + 50}" class="pos">{POS[f]}</text>')
        for j, (m, lab, col) in enumerate(M):
            v = S[m][f]['ok']; yy = y + j * (bh + 3)
            o.append(f'<rect x="{x0}" y="{yy}" width="{v * sc:.1f}" height="{bh}" fill="{col}" rx="2"'
                     + (' stroke="#b77d10" stroke-dasharray="3 2"' if m == 's6_iter2' else '') + f'><title>{lab}: {v}/200</title></rect>'
                     f'<text x="{x0 + v * sc + 5:.1f}" y="{yy + 13}" class="v">{v}</text>')
        o.append(f'<line x1="{x0 + 200 * sc:.1f}" y1="{y - 3}" x2="{x0 + 200 * sc:.1f}" y2="{y + 4 * (bh + 3)}" stroke="#ccc" stroke-dasharray="2 2"/>')
    o.append('</svg>')
    return ''.join(o)


def fixed_rows():
    F = R['fixed']; o = []
    for k, ko in [('orig', '원래 교차로'), ('tee', 'T자'), ('skew', '비뚤어진'), ('narrow', '좁은'), ('double', '연속'), ('curve', '굽은'), ('pers', '난폭 운전자 300'), ('persbig', '난폭 운전자 1000')]:
        a, b = F['s2'][k], F['s2'][k]['r4_success']
        o.append(f"<tr><td>{ko}</td><td>{b * 100:.1f}</td><td><b>{a['success'] * 100:.1f}</b></td><td>{a['coll_fault'] * 100:.1f}</td></tr>")
    return ''.join(o)


legend = ''.join(f'<span class="lg"><i style="background:{c}"></i>{l}</span>' for _, l, c in M)
P = R['paired']
html = f'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>밤 작업 보고 · 특수 상황 운전 학습</title>
<style>
body{{font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif;max-width:880px;margin:24px auto;padding:0 16px;color:#1d2430;line-height:1.55}}
h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:17px;margin:28px 0 8px;border-bottom:2px solid #e6e9ee;padding-bottom:4px}}
.top{{background:#f3f7ff;border:1px solid #cfe0ff;border-radius:10px;padding:12px 16px}} .top li{{margin:3px 0}}
table{{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0}} td,th{{border-bottom:1px solid #e6e9ee;padding:5px 8px;text-align:left}} th{{background:#f7f8fa}}
.fl{{font-size:14px;font-weight:600;fill:#1d2430}} .pos{{font-size:12px;fill:#6b7480}} .v{{font-size:12px;fill:#333}}
.lg{{display:inline-block;margin-right:14px;font-size:13px}} .lg i{{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-1px}}
.ok{{color:#1a7f37;font-weight:600}} .no{{color:#b42318;font-weight:600}} .muted{{color:#6b7480;font-size:13px}} code{{background:#f3f4f6;padding:1px 4px;border-radius:3px;font-size:12.5px}}
ul{{padding-left:20px}}
</style></head><body>
<h1>밤 작업 보고 — 특수 상황 운전 학습</h1>
<div class="muted">2026-12-10 아침 · 숫자는 모두 처음 쓰는 시험 시드 (900100–299, 상황마다 200 판)</div>

<div class="top"><ul>
<li><b>채택 모델은 s2.</b> 밤새 7 번 고쳐 봤지만, 기준(안전 포함)을 넘은 새 모델은 없었음.</li>
<li><b>처음 보는 특수 상황</b>: s2 는 장애물 142/200, 무신호 116/200, 회전교차로 158/200. 선생님(규칙)은 180·162·190. 아직 차이가 큼.</li>
<li><b>원래 실력은 유지</b>: 원래 교차로 8 세트 성공률이 r4 이상 (차이는 작아 의미 있는 차이는 아님).</li>
</ul></div>

<h2>1. 처음 보는 특수 상황 (성공 / 200)</h2>
<div>{legend}</div>
{bars()}
<div class="muted">외삽 = 시험 조건(차로폭·출현 거리 등)이 학습 범위 밖. 보간 = 학습 범위 안 (장애물·막다른 길은 밤중에 범위를 넓혀서 보간이 됨).
* 막다른 길의 굽은 각 75° 는 학습 범위 45–65° 와 85–100° 사이의 빈 곳.</div>
<table><tr><th>같은 시드 짝 비교</th><th>무신호</th><th>장애물</th><th>회전교차로</th></tr>
<tr><td>s2 vs s1 (s2 만 성공 / s1 만 성공)</td><td>{P['s2_vs_s1']['uns']['only_a']} / {P['s2_vs_s1']['uns']['only_b']} <span class="ok">의미 있음</span></td><td>{P['s2_vs_s1']['obs']['only_a']} / {P['s2_vs_s1']['obs']['only_b']} <span class="ok">의미 있음</span></td><td>{P['s2_vs_s1']['rot']['only_a']} / {P['s2_vs_s1']['rot']['only_b']} 차이 없음</td></tr>
<tr><td>s6_iter2 vs s2</td><td>{P['s6_iter2_vs_s2']['uns']['only_a']} / {P['s6_iter2_vs_s2']['uns']['only_b']} <span class="ok">의미 있음</span></td><td>{P['s6_iter2_vs_s2']['obs']['only_a']} / {P['s6_iter2_vs_s2']['obs']['only_b']} <span class="ok">의미 있음</span></td><td>{P['s6_iter2_vs_s2']['rot']['only_a']} / {P['s6_iter2_vs_s2']['rot']['only_b']} 차이 없음</td></tr></table>
<ul>
<li><b>막다른 길 (후진 방향 전환)</b>: 학생은 아직 못 함 — s1·s2·s6_iter2 모두 0/101. 길 다시 찾기는 99/99. 밤에 고친 건 <b>선생님</b>의 방향 전환 (101/101).</li>
<li><b>s6_iter2 를 안 쓴 이유</b>: 무신호·장애물은 확실히 좋지만, 막다른 길에서 내 잘못 충돌 0 → 31 건, 난폭 운전자 1000 판 내 잘못 충돌 1.7 → 2.4 %. 안전 기준 탈락.
그리고 시험 결과를 보고 고르면 시험이 오염되므로 정해 둔 기준대로 s2 유지.</li>
<li>s6_iter2 에서 일시정지 위반이 29 → 6 으로 줄었음. 새로 넣은 "정지 마침" 신호 덕으로 보이지만, 다른 변경과 섞여 있고 학습 1 회라 확정 아님.</li>
</ul>

<h2>2. 원래 실력 (원래 교차로 맵)</h2>
<table><tr><th>세트</th><th>r4 성공 %</th><th>s2 성공 %</th><th>s2 내 잘못 충돌 %</th></tr>{fixed_rows()}</table>
<div class="muted">성공률은 8 세트 모두 s2 ≥ r4 이지만 의미 있는 차이는 아님 (난폭 1000: p≈.22). 내 잘못 충돌은 r4 와 구별 안 됨 (1000 판 17 vs 14 건, p=.58).</div>

<h2>3. 밤새 해 본 것 (7 번)</h2>
<table><tr><th>#</th><th>바꾼 것</th><th>결과</th><th>판정</th></tr>
<tr><td>1</td><td>위험 장면 많은 자료로 r4 추가 학습 (n1)</td><td>난폭 운전자 1000 판 내 잘못 충돌 r4 14 · n1 15 → 효과 없음</td><td class="no">버림</td></tr>
<tr><td>2</td><td>특수 상황 6 종 + 새 입력 (물체·명령) 으로 재학습 (s1)</td><td>골목·보호구역은 됨. 장애물·막다른 길은 거의 못 함</td><td>발판</td></tr>
<tr><td>3</td><td>장애물·막다른 길 학습 범위 넓힘 + 어려운 장면 가중 (s2)</td><td>장애물 103 → 142, 무신호 100 → 116</td><td class="ok">채택</td></tr>
<tr><td>4</td><td>장애물 우회 경로를 지도 차로로 줌 (s3)</td><td>장애물은 좋아졌지만 무신호가 나빠짐 (손실의 84 % 를 갇힌 방향 전환 장면이 차지)</td><td class="no">버림</td></tr>
<tr><td>5</td><td>선생님 방향 전환 버그 고침 + 단계 정보 입력 (s4)</td><td>학생이 처음으로 방향 전환을 끝냄. 그러나 그 뒤 일시정지 위반, 장애물 퇴행</td><td class="no">버림</td></tr>
<tr><td>6</td><td>가중치 상한 + 정지 유지 강조 (s5)</td><td>회차마다 "영원히 대기" ↔ "굴러서 통과"</td><td class="no">버림</td></tr>
<tr><td>7</td><td>"정지 마침" 신호 입력 (s6)</td><td>무신호·장애물 ↑, 막다른 길 충돌·난폭 운전자 충돌 ↑</td><td class="no">버림 (참고용 평가만)</td></tr></table>

<h2>4. 배운 것</h2>
<ul>
<li><b>잡음이 크다</b>: 100 판에서 보인 차이가 1000 판에선 사라짐 (n1). 50 판 차이 5–10 판은 잡음. 학생 천장은 선생님 (무신호 81 %).</li>
<li><b>시험 조건 vs 학습 범위</b>: 학습 범위 밖(외삽)은 거의 안 늘었고, 범위 안(보간)으로 바꾼 장애물만 크게 늘었음.</li>
<li><b>선생님 버그가 학습을 오염</b>: 학생이 연석에 조금 더 붙으면 선생님 계획이 엉터리 → 그 "정답"을 8 배로 학습.</li>
<li><b>가중치 곱이 손실을 삼킴</b>: ×5 × ×8 = ×40 이 갇힌 장면에 붙어 다른 상황 학습이 묻힘.</li>
<li><b>필요한 상태가 입력에 없으면</b> 같은 화면에 "서" 와 "가" 정답이 섞여 → 굴러 넘거나 영원히 기다림. 신호 하나 (정지 마침) 로 줄어듦.</li>
<li><b>장애물 행동이 체크포인트마다 불안정</b> (같은 조리법에서도 크게 오르내림). 원인 못 찾음.</li>
</ul>

<h2>5. 밤중에 정정한 내 말</h2>
<table><tr><th>처음 말</th><th>바로잡은 것</th></tr>
<tr><td>r4 내 잘못 충돌 6 %</td><td>100 판 잡음. 300 판에서 3.0 % (선생님 1.7 %)</td></tr>
<tr><td>r4 충돌은 대부분 선생님과 같은 판</td><td>1000 판에선 14 건 중 11 건이 r4 만 (그래도 선생님과 차이는 p=.12, "2 배" 아님)</td></tr>
<tr><td>선생님 59/60</td><td>조정에 쓴 판 기준. 새 시드에선 회전교차로 95 %, 무신호 81 %, 장애물 90 %</td></tr>
<tr><td>막다른 길 58 %</td><td>전부 쉬운 "길 다시 찾기". 후진 방향 전환은 0/21</td></tr>
<tr><td>무신호 60 → 70 개선</td><td>잡음 범위 (p=.125)</td></tr></table>

<h2>6. 못 한 것 · 다음</h2>
<ul>
<li>학생 후진 방향 전환 (s6 에 고친 방향 전환 정답을 다시 넣기)</li>
<li>장애물 행동이 흔들리는 원인 찾기</li>
<li>두 번째 학습 시드 (지금은 모델마다 1 회 학습)</li>
<li>시나리오 뷰어를 주 뷰어에 합치기 (지금은 따로)</li>
</ul>
<div class="muted">절차 메모: 선생님·s1·s2 최종 평가가 s6 학습 중에 돌았음 (계획은 학습 뒤). s2 는 00:33 에 고정됐고 기준도 그대로라 숫자는 깨끗함.</div>

<h2>7. 링크</h2>
<ul>
<li>장면 보기 (최종 시드, s2 실패·성공 + 같은 판 선생님): <a href="http://127.0.0.1:8850/index.html?cat=final">http://127.0.0.1:8850/index.html?cat=final</a></li>
<li>주 뷰어: <a href="http://127.0.0.1:8830/drive_sim/">http://127.0.0.1:8830/drive_sim/</a></li>
<li>진행 페이지: <a href="http://127.0.0.1:8830/drive_sim/night/progress.html">http://127.0.0.1:8830/drive_sim/night/progress.html</a></li>
<li>자세한 요약: <code>drive_sim/night/final_summary.md</code> · 숫자: <code>drive_sim/night/final_results.json</code> · 기록: <code>drive_sim_x/SCENARIOS.md</code></li>
</ul>
<hr><div class="muted">만든 시각 {time.strftime('%Y-%m-%d %H:%M')} · 입력: drive_sim/night/final_results.json (생성 {R['created']}), review/final_verify.md, drive_sim_x7/data/eval_s/*_final.json · 생성: drive_sim_x7/report_html.py</div>
</body></html>'''
open('../drive_sim/night/report.html', 'w', encoding='utf-8').write(html)
print('ok', len(html))
