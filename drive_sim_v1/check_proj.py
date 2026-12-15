"""Geometry check: project agents with rig.json (python pinhole) and compare with three.js projection captured in the browser (logs/js_proj.json)."""
import json, math, numpy as np, time
rig = json.load(open('app/rig.json', encoding='utf-8'))
js = json.load(open('logs/js_proj.json', encoding='utf-8'))
ex, ey, yaw = js['e'][:3]; errs = []
for o in js['out']:
    c = rig['cams'][o['cam']]
    dx, dy = o['x'] - ex, o['y'] - ey
    pe = np.array([math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy, 0.58])   # world -> ego
    pc = np.array(c['R_cam_from_ego']) @ pe + np.array(c['t_cam_from_ego'])
    K = np.array(c['K']); u, v = (K @ (pc / pc[2]))[:2]
    errs.append(math.hypot(u - o['uv'][0], v - o['uv'][1]))
r = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['app/rig.json', 'logs/js_proj.json'], n=len(errs), max_px=round(max(errs), 4), mean_px=round(float(np.mean(errs)), 4))
json.dump(r, open('logs/proj_check.json', 'w'), indent=1); print(r)
