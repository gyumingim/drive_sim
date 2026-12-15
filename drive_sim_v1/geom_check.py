"""Geometry sanity check (before any training). Uses ONLY app/rig6.json for projection (independent of the renderer's ray code):
1) object test: centre (mid-height) of every car / ped / static box -> pixel; the renderer's id buffer at that pixel must be that box
   (or a nearer box = occlusion). 'miss' = lands on ground/sky = geometry error.
2) ground test: random raster cells (road / lane / marking) within 25 m -> pixel; rendered ground class there must match (or a box occludes).
3) IPM test: warp all 6 images to a flat-ground BEV with the rig (homography), classify colours, compare to the GT raster.
Out: logs/geom_check.json + logs/geom_overlay_*.png"""
import json, math, time, numpy as np
from PIL import Image, ImageDraw
import world as W
W.write_rig('app/rig6.json')
rig = json.load(open('app/rig6.json', encoding='utf-8'))['cams']
cat = json.load(open('app/data/catalog.json', encoding='utf-8')); gms = {m['key']: m['static'] for m in cat['maps']}
Rn = W.Renderer(); rng = np.random.default_rng(0)
def w2c(c, P, ego):   # world (N,3) -> pixel (u, v, Z) using rig json only
    ex, ey, yaw = ego; d = P[:, :2] - [ex, ey]
    pe = np.stack([math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1], -math.sin(yaw) * d[:, 0] + math.cos(yaw) * d[:, 1], P[:, 2]], 1)
    pc = pe @ np.array(c['R_cam_from_ego']).T + np.array(c['t_cam_from_ego']); K = np.array(c['K'])
    Z = pc[:, 2]; u = K[0, 0] * pc[:, 0] / Z + K[0, 2]; v = K[1, 1] * pc[:, 1] / Z + K[1, 2]
    return u, v, Z
obj = dict(match=0, occluded=0, miss=0); gnd = dict(match=0, occluded=0, miss=0); ipm_agree = []; ipm_lane = []; gcls = {}
for ri, row in enumerate(cat['rows']):
    e = json.load(open('app/' + row['file'], encoding='utf-8')); st = e['static']; gm = None if st else gms[row['map']]
    fr = e['drivers']['expert']['frames']
    r = W.build_raster(st, gm, np.array([f['e'][:2] for f in fr])); A = r.array()
    base = W.buildings(r, A, alley=bool(st and st['draw']['kind'] == 'alley')) + W.static_boxes(st)
    for fi in np.linspace(0, len(fr) - 1, 5).astype(int):
        f = fr[fi]; ego = f['e'][:3]; bx = base + W.agent_boxes(f)
        imgs, ids = Rn.render(r, A, ego, bx, want_ids=True)
        B = np.array([b[:7] for b in bx]); kinds = [b[7] for b in bx]
        P = np.stack([B[:, 0], B[:, 1], B[:, 6] + B[:, 5] / 2], 1)
        for ci, c in enumerate(rig):
            u, v, Z = w2c(c, P, ego)
            ok = (Z > 0.5) & (u >= 0) & (u < W.IMW) & (v >= 0) & (v < W.IMH) & np.array([k in ('car', 'ped', 'scar', 'cone', 'barrier', 'wall') for k in kinds])
            ok &= np.hypot(B[:, 0] - ego[0], B[:, 1] - ego[1]) < 60
            for k in np.where(ok)[0]:
                h = ids[ci, int(v[k]), int(u[k])]
                obj['match' if h == k else 'occluded' if h >= 0 else 'miss'] += 1
            # ground points
            ex, ey = ego[:2]; th = rng.uniform(0, 2 * math.pi, 400); rr = rng.uniform(4, 25, 400)
            X, Y = ex + rr * np.cos(th), ey + rr * np.sin(th); cls = r.lookup(A, X, Y).astype(np.int64)
            u, v, Z = w2c(c, np.stack([X, Y, np.zeros_like(X)], 1), ego)
            ok = (Z > 0.5) & (u >= 1) & (u < W.IMW - 1) & (v >= 1) & (v < W.IMH - 1) & np.isin(cls, (W.ROAD, W.WLINE, W.YLINE, W.MARK))
            for k in np.where(ok)[0]:
                h = ids[ci, int(v[k]), int(u[k])]
                o = 'match' if h == -2 - cls[k] else 'occluded' if h >= 0 else 'miss'; gnd[o] += 1
                gcls.setdefault(int(cls[k]), dict(match=0, occluded=0, miss=0))[o] += 1
        # IPM: ego-frame ground grid (0.1 m) -> nearest camera that sees it -> colour -> class
        gx, gy = W._GX.ravel(), W._GY.ravel(); ce, se = math.cos(ego[2]), math.sin(ego[2])
        WX, WY = ego[0] + ce * gx - se * gy, ego[1] + se * gx + ce * gy; gtc = r.lookup(A, WX, WY)
        col = np.full((len(gx), 3), np.nan); hitbox = np.zeros(len(gx), bool)
        for ci, c in enumerate(rig):
            u, v, Z = w2c(c, np.stack([WX, WY, np.zeros_like(WX)], 1), ego)
            ok = (Z > 0.5) & (u >= 0) & (u < W.IMW) & (v >= 0) & (v < W.IMH) & np.isnan(col[:, 0])
            col[ok] = imgs[ci, v[ok].astype(int), u[ok].astype(int)]; hitbox[ok] = ids[ci, v[ok].astype(int), u[ok].astype(int)] >= 0
        seen = ~np.isnan(col[:, 0]) & ~hitbox & (np.hypot(gx, gy) < 15)
        pred = np.argmin(((col[seen][:, None, :] - W.GROUND_COL[None]) ** 2).sum(-1), 1)
        ipm_agree.append(float((pred == gtc[seen]).mean()))
        L = np.isin(gtc[seen], (W.WLINE, W.YLINE)); ipm_lane.append(float(np.isin(pred[L], (W.WLINE, W.YLINE)).mean()) if L.sum() > 20 else np.nan)
    if ri < 4:   # overlay: projected box corners (green) on the 6 images
        canvas = np.concatenate([np.concatenate(list(imgs[:3]), 1), np.concatenate(list(imgs[3:]), 1)], 0).copy()
        im = Image.fromarray(canvas); dr = ImageDraw.Draw(im)
        for ci, c in enumerate(rig):
            ox, oy = (ci % 3) * W.IMW, (ci // 3) * W.IMH
            for b in bx:
                if b[7] not in ('car', 'ped', 'scar') or math.hypot(b[0] - ego[0], b[1] - ego[1]) > 50: continue
                cb, sb = math.cos(b[2]), math.sin(b[2])
                cor = np.array([[b[0] + cb * sx * b[3] / 2 - sb * sy * b[4] / 2, b[1] + sb * sx * b[3] / 2 + cb * sy * b[4] / 2, z]
                                for sx in (-1, 1) for sy in (-1, 1) for z in (0, b[5])])
                u, v, Z = w2c(c, cor, ego)
                if (Z > 0.5).all():
                    for uu, vv in zip(u, v):
                        if 0 <= uu < W.IMW and 0 <= vv < W.IMH: dr.point((ox + uu, oy + vv), fill=(0, 255, 0))
        im.resize((im.width * 2, im.height * 2), Image.NEAREST).save(f"logs/geom_overlay_{row['map']}.png")
res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['app/rig6.json', 'app/data (v1 viewer episodes, seeds 2.9e9+1..10)'],
           objects=obj, obj_miss_rate=obj['miss'] / max(1, sum(obj.values())), ground=gnd, ground_miss_rate=gnd['miss'] / max(1, sum(gnd.values())), ground_by_class={W.__dict__ and ['off','walk','road','wline','yline','mark','grass','apron'][k]: v for k, v in sorted(gcls.items())},
           note_ground='a miss on a thin line (0.12 m) is mostly pixel quantisation: the point is projected exactly, the id buffer holds the class at the pixel centre',
           ipm_class_agreement_mean=float(np.mean(ipm_agree)), ipm_lane_recall_mean=float(np.nanmean(ipm_lane)), n_frames=len(ipm_agree))
json.dump(res, open('logs/geom_check.json', 'w'), indent=1); print(json.dumps(res, indent=1))
