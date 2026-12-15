"""How much does ego perception hide, and how often does it change the expert's plan? (seeds 100000-100029)"""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, sim
inr = occl = mem = 0; frames = changed = 0; ped_inr = ped_occ = 0
for seed in range(100000, 100030):
    w = sim.World(seed)
    while True:
        xy = np.array([w.ego['x'], w.ego['y']])
        ids_now = {c['id'] for c in w.perc_cars if c['vis'] == 1}
        for c in w.cars:
            if np.linalg.norm(c['p'] - xy) < sim.PERC_RANGE:
                inr += 1; occl += c['id'] not in ids_now
        mem += sum(c['vis'] == 2 for c in w.perc_cars)
        pv = {p['id'] for p in w.perc_peds if p['vis'] == 1}
        for p in w.peds:
            if np.linalg.norm(p['p'] - xy) < sim.PERC_RANGE: ped_inr += 1; ped_occ += p['id'] not in pv
        a = sim.expert_plan(w)
        if w.step_i % 5 == 0:
            sim.PERCEPTION = False; b = sim.expert_plan(w); sim.PERCEPTION = True
            frames += 1; changed += float(np.abs(a - b).max()) > 0.5
        if w.step(a): break
out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seeds='100000-100029', car_instances_in_range=inr, occluded_share=round(occl / inr, 3),
           remembered_tracks_per_frame=round(mem / max(1, frames * 5), 2), ped_instances_in_range=ped_inr, ped_occluded_share=round(ped_occ / max(1, ped_inr), 3),
           expert_plan_changed_by_perception_share=round(changed / frames, 3), frames_compared=frames)
json.dump(out, open('analysis/perception_stats.json', 'w'), indent=1); print(out)
