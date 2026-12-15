"""Render 6-camera frames + ground truth from the rule expert driving sim_snapshot.
Usage: python gen_data.py --split train --seeds 0 300 --every 8 --procs 4
Output: data/<split>_imgs.npy (N,6,H,W,3) uint8, data/<split>_labels.npz, data/<split>_meta.json
GT objects are in the ego frame (x forward, y left), yaw relative to ego. visible = >= MIN_PX pixels in the id buffers
of the 6 cameras (in frustum and not fully occluded)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, json, math, time
import numpy as np
from multiprocessing import Pool
import sim_snapshot as sim
import render as R

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_OBJ = 64
LABEL_R = 75.0     # store objects within this (Euclidean, ego frame) range
MIN_PX = 3


def light_label(w):
    """Ego approach heads: (main, left) states, valid while the ego front has not passed the stop line (+1 m, as sim)."""
    e, r = w.ego, w.route
    main, left = w.lights()[r.a]
    front = e['s'] + sim.CAR_L / 2
    valid = front < r.s_stop + 1.0
    # is the ego's own head visible in the front camera? (project the head centre, check frustum + facing + depth)
    vis = 0
    ego = R.ego_pose(w)
    cam = R.RIG[0]
    O, A = R.cam_world(cam, ego)
    for h in R.SIG_HEADS:
        if h['a'] != r.a or h['kind'] != 'main':
            continue
        L = h['lamps'][1]
        pc = A @ (L - O)
        if pc[2] > 0.5:
            f = cam['K'][0, 0]; u = f * pc[0] / pc[2] + cam['K'][0, 2]; v = f * pc[1] / pc[2] + cam['K'][1, 2]
            vis = int(0 <= u < R.W_IMG and 0 <= v < R.H_IMG)
    dist_stop = r.s_stop - front
    return [main, left, int(valid), vis, r.turn, w.route_color(r, w.lights())], float(dist_stop)


def frame_objects(w, ids):
    ex, ey, eyaw = R.ego_pose(w)
    c, s = math.cos(eyaw), math.sin(eyaw)
    uid, cnt = np.unique(ids, return_counts=True)
    px = dict(zip(uid.tolist(), cnt.tolist()))
    rows = []
    for cc in w.cars:
        dx, dy = cc['p'][0] - ex, cc['p'][1] - ey
        x, y = c * dx + s * dy, -s * dx + c * dy
        d = math.hypot(x, y)
        if d > LABEL_R:
            continue
        n = px.get(cc['id'], 0)
        rows.append([0, x, y, float(sim.wrap(cc['yaw'] - eyaw)), sim.CAR_L, sim.CAR_W, n, int(n >= MIN_PX), d, cc['v'], cc['id']])
    for p in w.peds:
        dx, dy = p['p'][0] - ex, p['p'][1] - ey
        x, y = c * dx + s * dy, -s * dx + c * dy
        d = math.hypot(x, y)
        if d > LABEL_R:
            continue
        n = px.get(R.PED_ID0 + p['id'], 0)
        yaw = math.atan2(p['vel'][1], p['vel'][0])
        rows.append([1, x, y, float(sim.wrap(yaw - eyaw)), 0.44, 0.56, n, int(n >= MIN_PX), d, float(np.linalg.norm(p['vel'])), R.PED_ID0 + p['id']])
    rows.sort(key=lambda r: r[8])
    out = np.zeros((MAX_OBJ, 11), np.float32); out[:, 0] = -1
    rows = rows[:MAX_OBJ]
    if rows:
        out[:len(rows)] = np.array(rows, np.float32)
    return out, len(rows)


def run_episode(args):
    seed, every = args
    w = sim.World(seed)
    imgs, objs, nobj, lights, dstop, meta = [], [], [], [], [], []
    while True:
        if w.step_i % every == 0:
            im, ids = R.render_world(w)
            o, n = frame_objects(w, ids)
            ll, ds = light_label(w)
            imgs.append(im); objs.append(o); nobj.append(n); lights.append(ll); dstop.append(ds)
            meta.append([seed, w.step_i, w.ego['x'], w.ego['y'], w.ego['yaw'], w.ego['v'], w.route.id])
        if w.step(sim.expert_plan(w)):
            break
    return (np.stack(imgs), np.stack(objs), np.array(nobj), np.array(lights, np.int64), np.array(dstop, np.float32),
            np.array(meta, np.float64), w.metrics())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='train'); ap.add_argument('--seeds', type=int, nargs=2, default=[0, 300])
    ap.add_argument('--every', type=int, default=8); ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    seeds = list(range(*a.seeds))
    res = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap(run_episode, [(s, a.every) for s in seeds])):
            res.append(r)
            if i % 20 == 0:
                print(f'{i}/{len(seeds)} episodes, frames so far {sum(len(x[0]) for x in res)}, {time.time() - t0:.0f}s', flush=True)
    imgs = np.concatenate([r[0] for r in res]); objs = np.concatenate([r[1] for r in res])
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    np.save(os.path.join(HERE, 'data', f'{a.split}_imgs.npy'), imgs)
    np.savez(os.path.join(HERE, 'data', f'{a.split}_labels.npz'), objs=objs, nobj=np.concatenate([r[2] for r in res]),
             lights=np.concatenate([r[3] for r in res]), dist_stop=np.concatenate([r[4] for r in res]),
             meta=np.concatenate([r[5] for r in res]))
    vis = objs[..., 7] > 0
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), split=a.split, seeds=a.seeds, every_steps=a.every, dt=sim.DT,
                frames=int(len(imgs)), episodes=len(seeds), img_shape=list(imgs.shape[1:]), cams=R.CAMS,
                cam_height=R.CAM_Z, min_px_visible=MIN_PX, label_range_m=LABEL_R, sim='sim_snapshot.py (md5 of drive_sim/sim.py at copy: 2e7c11dacc9c0520050fb6a30b6c9881)',
                expert_outcomes={k: int(sum(r[6][k] for r in res)) for k in ('completed', 'collision_car', 'collision_ped', 'red', 'off_route', 'timeout')},
                n_cars_visible=int(((objs[..., 0] == 0) & vis).sum()), n_cars_invisible=int(((objs[..., 0] == 0) & ~vis).sum()),
                n_peds_visible=int(((objs[..., 0] == 1) & vis).sum()), n_peds_invisible=int(((objs[..., 0] == 1) & ~vis).sum()),
                light_valid_frames=int(np.concatenate([r[3] for r in res])[:, 2].sum()),
                bytes_imgs=int(imgs.nbytes), seconds=round(time.time() - t0, 1),
                columns_objs=['cls(0car,1ped,-1pad)', 'x', 'y', 'yaw_rel', 'len', 'wid', 'px_count', 'visible', 'dist', 'speed', 'id'],
                columns_lights=['main', 'left', 'valid', 'head_in_front_cam', 'route_turn', 'route_color'], colors='0 green 1 yellow 2 red',
                columns_meta=['seed', 'step', 'ego_x', 'ego_y', 'ego_yaw', 'ego_v', 'route_id'])
    json.dump(info, open(os.path.join(HERE, 'data', f'{a.split}_meta.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
