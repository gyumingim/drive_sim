import json, time, sys, numpy as np
from PIL import Image
import world as W
cat = json.load(open('app/data/catalog.json', encoding='utf-8')); gms = {m['key']: m['static'] for m in cat['maps']}
R = W.Renderer()
for row in cat['rows']:
    e = json.load(open('app/' + row['file'], encoding='utf-8')); st = e['static']; gm = None if st else gms[row['map']]
    fr = e['drivers']['expert']['frames']
    t0 = time.time()
    ext = np.array([f['e'][:2] for f in fr])
    r = W.build_raster(st, gm, ext); A = r.array()
    bl = W.buildings(r, A, alley=bool(st and st['draw']['kind'] == 'alley')) + W.static_boxes(st)
    t1 = time.time()
    f = fr[len(fr) // 3]; ego = f['e'][:3]
    bx = bl + W.agent_boxes(f)
    imgs = R.render(r, A, ego, bx); t2 = time.time()
    gt = W.gt_bev(r, A, ego, bx); t3 = time.time()
    top = np.concatenate([imgs[4], imgs[1], imgs[0], imgs[2], imgs[5]], 1)
    bot = np.concatenate([np.zeros((96, 160 * 2, 3), np.uint8), imgs[3], np.zeros((96, 160 * 2, 3), np.uint8)], 1)
    bev = np.kron(W.bev_rgb(gt), np.ones((2, 2, 1), np.uint8))[:, :, :]
    mos = np.concatenate([top, bot], 0)
    canvas = np.zeros((max(192, 160), 800 + 170, 3), np.uint8); canvas[:192, :800] = mos; canvas[:160, 805:965] = bev
    Image.fromarray(canvas).save(f"logs/test/{row['map']}_{row['seed']}.png")
    print(row['map'], 'raster', r.w, r.h, f'{t1-t0:.1f}s', 'nb', len(bx), f'render {t2-t1:.2f}s gt {t3-t2:.2f}s', gt.reshape(5, -1).mean(1).round(3))
