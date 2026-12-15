"""Write app/rig.json + app/rig.html: calibration of the 3 virtual cameras (must match RIG in app_extra.js)."""
import json, math, os, time
H = os.path.dirname(os.path.abspath(__file__))
W, Hh = 320, 180
RIG = [dict(name='front_main', ko='앞 (주)', hfov=50, x=1.0, y=0.0, z=1.45, yaw=0),
       dict(name='left_pillar', ko='왼쪽 B필러', hfov=90, x=-0.3, y=1.0, z=1.30, yaw=75),
       dict(name='right_pillar', ko='오른쪽 B필러', hfov=90, x=-0.3, y=-1.0, z=1.30, yaw=-75)]
out = []
for c in RIG:
    fx = W / 2 / math.tan(math.radians(c['hfov'] / 2)); a = math.radians(c['yaw'])
    # R_cam<-ego (OpenCV camera: X right, Y down, Z forward); rows = camera axes in ego coords
    Rce = [[math.sin(a), -math.cos(a), 0.0], [0.0, 0.0, -1.0], [math.cos(a), math.sin(a), 0.0]]
    t = [c['x'], c['y'], c['z']]
    tce = [-sum(Rce[i][j] * t[j] for j in range(3)) for i in range(3)]
    out.append(dict(c, W=W, H=Hh, K=[[round(fx, 3), 0, W / 2], [0, round(fx, 3), Hh / 2], [0, 0, 1]],
                    vfov_deg=round(2 * math.degrees(math.atan(Hh / 2 / fx)), 3), R_cam_from_ego=[[round(v, 6) for v in r] for r in Rce],
                    t_cam_from_ego=[round(v, 6) for v in tce]))
meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ego_frame='x forward, y left, z up; origin = car centre on the ground (sim pose x, y, yaw)',
            camera_frame='OpenCV: X right, Y down, Z forward; pinhole, no distortion, pitch 0, roll 0',
            projection='p_cam = R @ p_ego + t; u = fx*X/Z + cx, v = fy*Y/Z + cy', world_to_three='sim (x, y, h) -> three (x, h, -y)', cams=out)
json.dump(meta, open(os.path.join(H, 'app', 'rig.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
rows = ''.join(f"<tr><td>{c['ko']}<br><span class=m>{c['name']}</span></td><td>{c['W']}×{c['H']}</td><td>{c['hfov']}° / {c['vfov_deg']:.1f}°</td>"
               f"<td>{c['K'][0][0]:.1f}</td><td>{c['W']//2}, {c['H']//2}</td><td>({c['x']}, {c['y']}, {c['z']})</td><td>{c['yaw']}°</td></tr>" for c in out)
html = f"""<!DOCTYPE html><html lang=ko><meta charset=utf-8><title>v1 카메라 설정</title>
<style>body{{background:#07090d;color:#e6e9ef;font:14px system-ui,'Malgun Gothic';max-width:900px;margin:30px auto;padding:0 16px}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #222a35;padding:6px 8px;text-align:left}}.m{{color:#8a93a1;font-size:12px}}a{{color:#6aa5ff}}
svg{{background:#0d1015;border-radius:10px}}</style>
<h2>가상 카메라 3대 (자차에 달림)</h2><p class=m><a href="index.html">← 3D 보기</a> · 원본 숫자: <a href="rig.json">rig.json</a> · 만든 시각 {meta['created']}</p>
<table><tr><th>카메라</th><th>해상도</th><th>화각 가로/세로</th><th>fx = fy (px)</th><th>cx, cy</th><th>위치 x,y,z (m)</th><th>방향 (왼쪽 +)</th></tr>{rows}</table>
<p>자차 좌표: x 앞, y 왼쪽, z 위, 원점 = 차 가운데 바닥. 카메라 좌표 (OpenCV): X 오른쪽, Y 아래, Z 앞. 왜곡 없음, 기울기 0.<br>
투영: p_cam = R·p_ego + t, u = fx·X/Z + cx, v = fy·Y/Z + cy. (R, t 는 rig.json)</p>
<svg width=360 height=300 viewBox="-9 -7.5 18 15"><g transform="scale(1,-1) rotate(90)">
<rect x=-2.25 y=-0.95 width=4.5 height=1.9 rx=.4 fill="#e8eef8"/>
{''.join(f'<path d="M{c["x"]},{c["y"]} L{c["x"]+7*math.cos(math.radians(c["yaw"]-c["hfov"]/2))},{c["y"]+7*math.sin(math.radians(c["yaw"]-c["hfov"]/2))} L{c["x"]+7*math.cos(math.radians(c["yaw"]+c["hfov"]/2))},{c["y"]+7*math.sin(math.radians(c["yaw"]+c["hfov"]/2))} Z" fill="{col}" fill-opacity=.25 stroke="{col}" stroke-width=.06/>' for c, col in zip(out, ['#2f7cf6', '#22c55e', '#f59e0b']))}
</g></svg><p class=m>위에서 본 화각 (위 = 차 앞). 파랑 앞, 초록 왼쪽, 주황 오른쪽.</p>"""
open(os.path.join(H, 'app', 'rig.html'), 'w', encoding='utf-8').write(html)
print('ok')
