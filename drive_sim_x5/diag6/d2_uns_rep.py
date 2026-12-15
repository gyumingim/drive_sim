"""cycle-6 diag: replicate s2 vs s3 on the unsignalised family, held-out params, OTHER seeds (900000-900049; not the final 900100+ set).
Run from drive_sim_x/:  python ../drive_sim_x5/diag6/d2_uns_rep.py CKPT NAME   (1 process, read-only; writes diag6/uns_rep_NAME.json)"""
import sys, json, os, time
sys.path.insert(0, os.getcwd())
import scen_eval
ck, name = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
t0 = time.time(); rows = []
for i in range(n):
    r = scen_eval.run(('uns', 900000 + i, True, False, ck))
    rows.append(dict(seed=r['seed'], out=r['out'], tags=r['tags'], m={k: float(v) for k, v in r['m'].items() if isinstance(v, (int, float))}))
o = [r['out'] for r in rows]
json.dump(dict(created=time.strftime('%F %T'), ckpt=ck, rows=rows, summary={k: o.count(k) for k in set(o)}, sec=time.time() - t0),
          open(os.path.join(os.path.dirname(__file__), f'uns_rep_{name}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
print(name, {k: o.count(k) for k in set(o)}, round(time.time() - t0), 's')
