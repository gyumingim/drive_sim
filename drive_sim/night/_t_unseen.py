import sys, os, time; sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'night'))
import unseen; unseen.register()
import eval_maps, maps
from multiprocessing import Pool
if __name__ == '__main__':
    t0 = time.time()
    for nm in ['yjunc', 'five']:
        mp = maps.MAPS[nm]; print(nm, 'routes', len(mp.routes), 'ego', len(mp.ego_routes), 'lanes', len(maps.lane_chunks_g(mp)[0]))
        jobs = [(nm, s, d, ck, False, 1) for s in range(400000, 400030) for d, ck in [('expert', None), ('r4', 'data/student_r4.pt')]]
        with Pool(8) as p: R = p.map(eval_maps.run, jobs)
        for d in ['expert', 'r4']:
            rs = [r['m'] for r in R if r['driver'] == d]
            agg = {k: round(sum(float(m[k]) for m in rs) / len(rs), 2) for k in ['completed', 'collision_car', 'collision_ped', 'coll_fault', 'red', 'off_route', 'timeout']}
            print(nm, d, agg)
        print([ (r['seed'], r['ctx']) for r in R if r['driver']=='expert' and r['ctx']][:5])
    print(time.time() - t0)
