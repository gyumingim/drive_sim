import sys, json, numpy as np
sys.path.insert(0, 'diag'); sys.path.insert(0, '.')
from multiprocessing import Pool
import d2_roll
if __name__ == '__main__':
    held = sys.argv[1] == '1'; seeds = range(900050, 900100) if held else range(8100000, 8100050); mode = sys.argv[2]
    with Pool(4) as p: res = p.map(d2_roll.job, [('obs', s, held, mode, 'data/student_s1.pt') for s in seeds], chunksize=1)
    json.dump(res, open(f'diag/obs50_{"held" if held else "train"}_{mode}.json', 'w'), default=str)
    import collections; C = collections.Counter(); rows = []
    for r in res:
        z = r['zone']; b0 = z['s0'] + 1; back = b0 + 12; front = z['s1'] - 15; tr = r['tr']; last = tr[-1]
        kind = r['params']['kind']
        if r['ok']: C[(kind, 'ok')] += 1; continue
        if not r['hit']: C[(kind, 'timeout/off', 'off' if r['off'] else 'to')] += 1; rows.append((r['seed'], kind, 'TO', round(last[0]-back,1), last[1], last[2])); continue
        rel = last[0] + 2.25 - back   # ego front vs zone start
        L = front - back
        where = 'before zone' if rel < 0 else 'entry third' if rel < L/3 else 'middle' if rel < 2*L/3 else 'exit third' if rel < L + 2 else 'after zone'
        waited = min(t[3] for t in tr) < 1.0
        C[(kind, r['hit'][1], where, 'lat_vs_bypass<-0.5' if last[2] < -0.5 else 'near bypass' if last[2] < 0.5 else 'left of bypass')] += 1
        rows.append((r['seed'], kind, r['hit'][1], round(rel,1), round(L,1), 'lat_nom', last[1], 'lat_byp', last[2], 'v', last[3], 'waited' if waited else ''))
    for k, v in sorted(C.items(), key=lambda x: -x[1]): print(v, k)
    for x in rows[:50]: print('  ', x)
