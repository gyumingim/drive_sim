"""cyc8 fix (2026-12-10): re-score stored eval JSONs with the corrected collision rule, WITHOUT re-driving.
Old rule (scen._collide): any collision with |v_prev| < 0.5 -> 'hit while stopped' -> coll_unavoid.
New rule: kind == 'collision_obj' (static barrier/curb) is ALWAYS ego fault.
An episode ends at its first collision, so m['collision_obj'] > 0 identifies the terminal collision as a static-object one.
Only scen_* sets are touched (the night suites have no static objects: drive_sim/maps.py has no collision_obj).
python rescore_obj.py IN.json [IN2.json ...]  -> writes data/eval_s/[xN_]<IN>_rescored.json (x8 data dir; originals untouched)."""
import json, sys, os, time


def rescore(fn):
    d = json.load(open(fn, encoding='utf-8'))
    changes = {}
    for k, s in d['sets'].items():
        if not k.startswith('scen_'):
            continue
        rows = s['per_seed']; n = 0
        for r in rows:
            if r['m'].get('collision_obj', 0) > 0:
                if r['out'] != 'fault':
                    assert r['out'] == 'unavoid', (fn, k, r['seed'], r['out'])
                    r['out'] = 'fault'; n += 1
                for e in (r.get('ctx') or {}).get('events', []) or []:
                    if e.get('type') == 'collision_obj' and not e.get('fault'):
                        e['fault'] = True; e['why'] = 'ego fault (static object; re-scored, was: ' + str(e.get('why')) + ')'
        sm = s['summary']; o = [r['out'] for r in rows]; N = len(rows)
        old = dict(fault=sm['fault'], unavoid=sm['unavoid'])
        sm.update(success=o.count('ok') / N, **{x: o.count(x) / N for x in ('fault', 'unavoid', 'off', 'red', 'timeout')})
        sm['coll_any'] = sm['fault'] + sm['unavoid']; sm['coll_fault'] = sm['fault']
        sm['obj_reclassified'] = n
        changes[k] = dict(n=N, reclassified=n, fault_before=round(old['fault'] * N), fault_after=round(sm['fault'] * N))
    d['rescored'] = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), input=os.path.abspath(fn).replace('\\', '/'),
                         input_mtime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(fn))),
                         rule='collision_obj -> always ego fault (was unavoid when |v_prev|<0.5)', script='rescore_obj.py', changes=changes)
    src = os.path.abspath(fn).replace(os.sep, '/').split('/')
    pre = '' if src[-4] == 'drive_sim_x8' else src[-4].replace('drive_sim_', '') + '_'
    out = os.path.join('data', 'eval_s', pre + os.path.basename(fn)[:-5] + '_rescored.json')
    json.dump(d, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    return out, changes


if __name__ == '__main__':
    for fn in sys.argv[1:]:
        out, ch = rescore(fn)
        print(out, {k: v for k, v in ch.items() if v['reclassified']})
