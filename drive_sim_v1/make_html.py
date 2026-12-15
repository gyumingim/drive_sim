import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, '..', 'drive_sim_x', 'rl1', 'index.html'), encoding='utf-8').read()
def R(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
R(":root { --bg:#eceef1; --panel:rgba(255,255,255,.78); --solid:#f7f8fa; --fg:#1f2329; --mut:#7a8088; --line:rgba(0,0,0,.08); --acc:#2f7cf6; --side:372px; }",
  ":root { --bg:#07090d; --panel:rgba(16,19,25,.82); --solid:#0d1015; --fg:#e6e9ef; --mut:#8a93a1; --line:rgba(255,255,255,.08); --acc:#2f7cf6; --side:330px; }")
R("background:rgba(255,255,255,.7); border:1px solid var(--line)", "background:rgba(255,255,255,.06); border:1px solid var(--line)")
R("#mx td.c { text-align:center; border-radius:6px; padding:3px 0; cursor:pointer; font-variant-numeric:tabular-nums; color:#1f2329; }",
  "#mx td.c { text-align:center; border-radius:6px; padding:3px 0; cursor:pointer; font-variant-numeric:tabular-nums; color:#0d1015; }")
R("#tl .trk { position:absolute; left:0; right:0; top:15px; height:5px; border-radius:3px; background:rgba(0,0,0,.09); }",
  "#tl .trk { position:absolute; left:0; right:0; top:15px; height:5px; border-radius:3px; background:rgba(255,255,255,.12); }\n  .camlab { position:fixed; pointer-events:none; font-size:11px; color:#cfd6e0; background:rgba(0,0,0,.55); padding:1px 6px; box-sizing:border-box; display:none; }")
R("<title>교차로 주행 시뮬레이터 · 시나리오 보기</title>", "<title>v1 · FSD 스타일 3D 주행 보기</title>")
R("<h1>시나리오 보기</h1>\n  <div class=\"mut\" style=\"padding:0 14px\">어떤 상황에서 누가 성공·실패했는지</div>",
  "<h1>3D 주행 보기 (FSD 스타일)</h1>\n  <div class=\"mut\" style=\"padding:0 14px\">e1 시뮬 · 선생님 / 학생 r2 · 판 10개 · <a style=\"color:#6aa5ff\" href=\"rig.html\">카메라 설정</a> · <a style=\"color:#ffb347;font-weight:600\" href=\"bev/\">AI 지도 모드 (카메라 6대 → BEV)</a></div>")
R('<button id="camTop" class="on">위에서</button><button id="camChase">뒤에서</button>',
  '<button id="camChase" class="on">뒤에서 (FSD)</button><button id="camTop">자유 시점</button>\n    <label class="mut"><input type="checkbox" id="camsOn" checked> 카메라 3대</label>')
R('<div class="mut" id="leg">파란 띠 = 계획 경로 (4초)<br>',
  '<div class="mut" id="leg">파란 띠 = 계획 경로 (4초) · <b style="color:#8fb0e0">■</b> 가까운/경로 위 차 · 흰 차 = 자차 · <b style="color:#ffb347">■</b> 가까운 사람<br>건물 = 꾸밈 (시뮬에 없음, 길 밖에 자동 배치)<br>단축키: 스페이스 재생, ←→ 한 칸, n/p 다음·이전 판<br>')
R('<button id="play">⏸</button>', '<button id="prevEp" title="이전 판 (p)">⏮</button><button id="play">⏸</button><button id="nextEp" title="다음 판 (n)">⏭</button>')
open(os.path.join(H, 'app', 'index.html'), 'w', encoding='utf-8').write(s)
print('ok')
