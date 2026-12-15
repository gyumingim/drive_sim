"""trace one obstacle episode: student drives, expert label computed at every step (not applied). Prints a compact timeline."""
import sys, numpy as np, sim, scen, student_s
from model import load_student
import torch; torch.set_num_threads(2)
def trace(ck, seed, held=True, every=20, quiet=False):
    sim.DEADZONE = 0.5
    net = load_student(ck); mp = scen.BUILDERS['obs'](seed, held=held); w = scen.SWorld(mp, seed)
    bp = mp.paths[1]; z = bp.zones[0]; opp = mp.paths[2]; oz = opp.zones[0] if opp.zones else None
    rows = []
    while True:
        st = student_s.plan_s(net, w); ex = scen.expert_plan_s(w)
        e = w.ego; sb, lat = bp.project(np.array([e['x'], e['y']]))
        L = lambda p: float(np.linalg.norm(np.diff(np.concatenate([np.zeros((1, 2)), p]), axis=0), axis=-1).sum())
        oc = sorted([(c['s'], c['v']) for c in w.cars if c['r'] is opp])
        # oncoming cars before the obstacle area (their s < their zone line + 5)
        pre = [(round(s_, 1), round(v_, 1)) for s_, v_ in oc if oz is None or s_ < oz['line'] + 30][-3:]
        rows.append((w.step_i, round(sb - z['line'], 2), round(lat, 2), round(e['v'], 2), round(L(st), 2), round(L(ex), 2), pre))
        if w.step(st): break
    m = w.metrics()
    if not quiet:
        print('outcome', 'ok' if m['completed'] else 'timeout/other', 'zone line', z['line'], 'peek', z['peek'], 'opp zone line', oz and oz['line'])
        for r in rows[::every]: print(r)
    return rows, m
if __name__ == '__main__':
    trace(sys.argv[1], int(sys.argv[2]), every=int(sys.argv[3]) if len(sys.argv) > 3 else 20)
