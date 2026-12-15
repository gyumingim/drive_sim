"""Known-value projection test for render.py, then sample frames from the sim. Usage: python test_render.py"""
import json, math, os, time
import numpy as np
from PIL import Image
import render as R
import sim_snapshot as sim

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
ego = (0.0, -300.0, math.pi / 2)      # far from the road: plain ground
res = []
for ci, (dist, size) in enumerate([(20.0, 2.0), (30.0, 2.0), (10.0, 1.0)]):
    cam = R.RIG[ci]
    # box face at camera depth `dist` along the camera axis, centered at camera height
    ang = math.radians(cam['yaw'])
    cx_e = cam['t'][0] + (dist + 0.05) * math.cos(ang); cy_e = cam['t'][1] + (dist + 0.05) * math.sin(ang)
    c, s = math.cos(ego[2]), math.sin(ego[2])
    wx, wy = ego[0] + c * cx_e - s * cy_e, ego[1] + s * cx_e + c * cy_e
    box = (wx, wy, ego[2] + ang, 0.05, size / 2, R.CAM_Z - size / 2, R.CAM_Z + size / 2, R.C_CAR, 7)
    rgb, depth, ids = R.render_cam(cam, ego, [box])
    ys, xs = np.where(ids == 7)
    f = cam['K'][0, 0]
    exp_px = f * size / dist
    got_w, got_h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    got_cu, got_cv = (xs.max() + xs.min() + 1) / 2, (ys.max() + ys.min() + 1) / 2
    d_center = float(depth[ys, xs].mean())
    r = dict(cam=cam['name'], dist=dist, size=size, f=round(f, 2), expected_px=round(exp_px, 2), got_w=int(got_w), got_h=int(got_h),
             expected_center=[R.W_IMG / 2, R.H_IMG / 2], got_center=[got_cu, got_cv], depth=round(d_center, 3))
    r['ok'] = bool(abs(got_w - exp_px) <= 1.0 and abs(got_h - exp_px) <= 1.0 and abs(got_cu - R.W_IMG / 2) <= 0.5
                   and abs(got_cv - R.H_IMG / 2) <= 0.5 and abs(d_center - dist) < 0.01)
    res.append(r); print(r)
out['projection_tests'] = res

# a box offset to the left by 3 m at 20 m: expected u = cx - f*3/20 (left in image)
cam = R.RIG[0]
box = (ego[0] - 3.0 * math.cos(0) , ego[1] + cam['t'][0] + 20.05, ego[2], 0.05, 0.5, 1.0, 2.0, R.C_CAR, 9)
# ego yaw = +90deg: ego-left = world -x
rgb, depth, ids = R.render_cam(cam, ego, [box])
ys, xs = np.where(ids == 9)
f = cam['K'][0, 0]
exp_u = R.W_IMG / 2 - f * 3.0 / 20.0; got_u = (xs.min() + xs.max() + 1) / 2
uv, z = R.project_ego_points(cam, np.array([[cam['t'][0] + 20.0, 3.0, 1.5]]))
r = dict(test='left_offset', expected_u=round(exp_u, 2), got_u=float(got_u), project_ego_points_u=round(float(uv[0, 0]), 2),
         ok=bool(abs(got_u - exp_u) <= 0.6 and abs(uv[0, 0] - exp_u) < 1e-6))
print(r); out['offset_test'] = r
# ground horizon check: a ground point at 20 m straight ahead -> v = cy + f*1.5/20
g = ids  # noqa
uv, z = R.project_ego_points(cam, np.array([[cam['t'][0] + 20.0, 0.0, 0.0]]))
out['ground_point_v'] = dict(expected=round(R.H_IMG / 2 + f * 1.5 / 20, 3), got=round(float(uv[0, 1]), 3))
print(out['ground_point_v'])

# sample frames from the sim
os.makedirs(os.path.join(HERE, 'samples'), exist_ok=True)
w = sim.World(3)
tt = []
for k in range(200):
    if k in (0, 60, 120):
        t0 = time.time(); imgs, ids = R.render_world(w); tt.append(time.time() - t0)
        top = np.concatenate([imgs[1], imgs[0], imgs[2]], 1); bot = np.concatenate([imgs[4], imgs[3], imgs[5]], 1)
        Image.fromarray(np.concatenate([top, bot], 0)).resize((R.W_IMG * 3 * 2, R.H_IMG * 2 * 2), Image.NEAREST).save(
            os.path.join(HERE, 'samples', f'seed3_step{k:03d}.png'))
    if w.step(sim.expert_plan(w)):
        break
out['render_s_per_frame_6cams'] = [round(x, 3) for x in tt]
print('render time per frame', tt)
out['all_ok'] = all(r['ok'] for r in res) and out['offset_test']['ok']
out['created'] = time.strftime('%Y-%m-%d %H:%M:%S')
json.dump(out, open(os.path.join(HERE, 'render_check.json'), 'w'), indent=1)
print('ALL OK' if out['all_ok'] else 'FAIL')
