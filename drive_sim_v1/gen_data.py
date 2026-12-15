"""PHASE 2 dataset: run the e1 sim (expert, e1 flags ON) on fresh seeds, render 6 camera images (160x96) + GT BEV (5 x 80 x 80, 0.5 m) per sampled frame.
python gen_data.py --split train --n 500   (seeds 2_910_000_000 + i)      python gen_data.py --split val --n 60   (seeds 2_920_000_000 + i)
Never EVAL-R1 1e9 / DEV 3.1e9 / EVAL-R2 4.0e9 / FINAL-LOCK 5.0e9. Resumable: one npz per episode in data/eps/. Family = FAMS[i % 14]."""
import argparse, json, os, sys, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import world as W
from export_v1 import _init as _sim_init, E1
SEED0 = dict(train=2_910_000_000, val=2_920_000_000)
FAMS = [('scen', 'obs'), ('scen', 'uns'), ('scen', 'rot'), ('scen', 'aly'), ('scen', 'sch'), ('scen', 'clo'), ('night', 'ctrl'), ('night', 'tee'),
        ('night', 'skew'), ('night', 'narrow'), ('night', 'double'), ('night', 'curve'), ('night', 'yjunc'), ('night', 'five')]
STEP = dict(train=10, val=5); CAP = dict(train=50, val=80)
OUT = os.path.join(HERE, 'data', 'eps')


def init():
    _sim_init()
    global R; R = W.Renderer()


def job(a):
    split, i = a
    seed = SEED0[split] + i; kind, what = FAMS[i % len(FAMS)]
    fn = os.path.join(OUT, f'{split}_{seed}.npz')
    if os.path.exists(fn): return fn, 'skip', 0
    t0 = time.time()
    try:
        if kind == 'scen':
            import scen_eval
            r = scen_eval.run((what, seed, False, True)); st = r['ep']['static']; fr = r['ep']['drivers']['expert']['frames']; gm = None
        else:
            import eval_maps, maps
            r = eval_maps.run((what, seed, 'expert', None, True, 1)); st = None; fr = r['ep']['frames']; gm = eval_maps.gmap_static(maps.MAPS[what])
        gm = json.loads(json.dumps(gm)) if gm else None
        ras = W.build_raster(st, gm, np.array([f['e'][:2] for f in fr])); A = ras.array()
        base = W.buildings(ras, A, alley=bool(st and st['draw']['kind'] == 'alley')) + W.static_boxes(st)
        idx = list(range(0, len(fr), STEP[split]))
        if len(idx) > CAP[split]: idx = [idx[k] for k in np.linspace(0, len(idx) - 1, CAP[split]).astype(int)]
        imgs, gts, poses = [], [], []
        for k in idx:
            f = fr[k]; ego = f['e'][:3]; bx = base + W.agent_boxes(f)
            imgs.append(R.render(ras, A, ego, bx)); gts.append(W.gt_bev(ras, A, ego, bx)); poses.append(f['e'])
        np.savez_compressed(fn + '.tmp.npz', img=np.stack(imgs), bev=np.stack(gts), pose=np.array(poses, np.float32), t=np.array(idx), seed=seed,
                            fam=what, n_frames_ep=len(fr), out=r.get('out', 'na'))
        os.replace(fn + '.tmp.npz', fn)
        return fn, 'ok', time.time() - t0
    except Exception as ex:
        import traceback
        return fn, 'ERR ' + repr(ex) + traceback.format_exc()[-400:], time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='train'); ap.add_argument('--n', type=int, default=20); ap.add_argument('--procs', type=int, default=3)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    man = os.path.join(HERE, 'data', f'manifest_{a.split}.json')
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), split=a.split, seeds=[SEED0[a.split], SEED0[a.split] + a.n - 1], fams=FAMS,
                   frame_step=STEP[a.split], cap=CAP[a.split], driver='expert (rule-based teacher)', sim=E1 + ' (e1 flags ON)', rig='app/rig6.json',
                   image=[W.IMH, W.IMW], bev=dict(m=W.BEV_M, res=W.BEV_RES, classes=W.CLASSES)), open(man, 'w'), indent=1)
    t0 = time.time(); done = 0; errs = 0
    with Pool(a.procs, initializer=init) as p:
        for fn, st, dt in p.imap_unordered(job, [(a.split, i) for i in range(a.n)]):
            done += 1
            if st.startswith('ERR'): errs += 1; print(fn, st, flush=True)
            el = time.time() - t0
            if done % 5 == 0 or done == a.n:
                print(f'{a.split} {done}/{a.n} err {errs} {el:.0f}s', flush=True)
                json.dump(dict(phase='phase2-data', detail=f'{a.split} episodes {done}/{a.n} (err {errs})', updated=time.strftime('%Y-%m-%d %H:%M:%S'),
                               eta=f'{el / done * (a.n - done) / 60:.0f} min'), open(os.path.join(HERE, 'status.json'), 'w'))
    print('DONE', a.split, done, 'err', errs, flush=True)
