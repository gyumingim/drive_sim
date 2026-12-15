"""(A) Did the visibility rule really reach the expert and the r3 data?
1) Rebuild the first episodes of r3_d0 (expert driving) and r3_d1 (student iter0 driving, DAgger) and compare the stored
   car/ped masks with (a) the perceived set and (b) the full (privileged) set.
2) Per-frame hidden share on the 100 eval seeds' first 30 (cars + peds; out of range vs occluded).
3) Expert plan with vs without perception, and the expert metrics with PERCEPTION off vs on (same seeds, same code)."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, sim, gen_data
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'))
for name, seed, policy in (('r3_d0', 0, ''), ('r3_d0', 1, ''), ('r3_d1', 5000, 'data/student_r3_iter0.pt')):
    D = np.load(f'data/{name}.npz'); sel = D['episode'] == seed
    res = {}
    for perceived in (1, 0):
        gen_data._net = None
        lv = [0.0, 0.5, 1.0]
        d, m = gen_data.run((seed, True, 2, lv, [90.0, 24, 60.0, perceived], policy, 0.5))
        same = d['car_m'].shape == D['car_m'][sel].shape and np.array_equal(d['car_m'], D['car_m'][sel]) and np.allclose(d['cars'], D['cars'][sel])
        res['perceived' if perceived else 'privileged'] = dict(match_stored=bool(same), cars_per_frame=round(float(d['car_m'].sum(1).mean()), 2),
                                                               peds_per_frame=round(float(d['ped_m'].sum(1).mean()), 2), frames=len(d['car_m']))
    res['stored_cars_per_frame'] = round(float(D['car_m'][sel].sum(1).mean()), 2)
    out[f'{name}_episode{seed}'] = res; print(name, seed, res, flush=True)
# hidden share per frame
hid = []; hid_occ = []; hid_rng = []
for seed in range(100000, 100030):
    w = sim.World(seed)
    while True:
        xy = np.array([w.ego['x'], w.ego['y']]); seen = {c['id'] for c in w.perc_cars if c['vis'] == 1}
        n = len(w.cars) + len(w.peds)
        if n:
            dc = [np.linalg.norm(c['p'] - xy) for c in w.cars]; dp = [np.linalg.norm(p['p'] - xy) for p in w.peds]
            seenp = {p['id'] for p in w.perc_peds if p['vis'] == 1}
            rng_ = sum(d >= sim.PERC_RANGE for d in dc) + sum(d >= sim.PERC_RANGE for d in dp)
            occ = sum(d < sim.PERC_RANGE and c['id'] not in seen for d, c in zip(dc, w.cars)) + \
                  sum(d < sim.PERC_RANGE and p['id'] not in seenp for d, p in zip(dp, w.peds))
            hid.append((rng_ + occ) / n); hid_occ.append(occ / n); hid_rng.append(rng_ / n)
        if w.step(sim.expert_plan(w)):
            break
out['hidden_share_per_frame'] = dict(mean_total=round(float(np.mean(hid)), 3), mean_occluded=round(float(np.mean(hid_occ)), 3),
                                     mean_out_of_range=round(float(np.mean(hid_rng)), 3), p90_total=round(float(np.percentile(hid, 90)), 3),
                                     frames=len(hid), seeds='100000-100029')
print(out['hidden_share_per_frame'], flush=True)
json.dump(out, open('analysis/verify_visibility.json', 'w'), indent=1)
