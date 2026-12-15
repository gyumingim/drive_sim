"""Generate expert imitation data. Usage: python gen_data.py --episodes 2400 --dart 1 --out data/train.npz
DART: the executed ego controls get noise (dart level random per episode) while labels are always the
clean expert plan from the actually visited state -> recovery examples."""
import argparse, time, json
import numpy as np
from multiprocessing import Pool
import sim

KEYS = ['ego', 'route', 'cars', 'car_m', 'peds', 'ped_m', 'lights']


def run(args):
    seed, dart, every, levels = args
    lvl = levels[seed % len(levels)] if dart else 0.0
    w = sim.World(seed, dart=lvl)
    out = {k: [] for k in KEYS + ['wps']}
    while True:
        wps = sim.expert_plan(w)
        if w.step_i % every == 0:
            o = sim.observe(w)
            for k in KEYS:
                out[k].append(o[k])
            out['wps'].append(wps.astype(np.float32))
        if w.step(wps):
            break
    m = w.metrics()
    return {k: np.stack(v) for k, v in out.items()}, m


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=2400)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--dart', type=int, default=1)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--out', default='data/train.npz')
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--levels', default='0,0.5,1.0', help='per-episode perturbation levels (cycled by seed)')
    a = ap.parse_args()
    t0 = time.time()
    levels = [float(x) for x in a.levels.split(',')]
    jobs = [(s, a.dart, a.every, levels) for s in range(a.seed0, a.seed0 + a.episodes)]
    parts, ms = [], []
    with Pool(a.procs) as p:
        for i, (d, m) in enumerate(p.imap(run, jobs, chunksize=4)):
            d['episode'] = np.full(len(d['wps']), jobs[i][0], np.int32)
            parts.append(d); ms.append(m)
            if (i + 1) % 200 == 0:
                print(f'{i + 1}/{a.episodes} episodes, {time.time() - t0:.0f}s', flush=True)
    data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    np.savez_compressed(a.out, **data)
    agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), samples=int(len(data['wps'])),
                expert_metrics_with_dart_noise=agg, seconds=round(time.time() - t0, 1))
    json.dump(info, open(a.out.replace('.npz', '_info.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))
