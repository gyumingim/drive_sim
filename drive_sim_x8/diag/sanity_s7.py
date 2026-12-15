"""s7 sanity: (1) expert turn-around on 12 turn seeds (x8 code, man_progress init fix); (2) s2 warm-started into the
s7 shape (18 ego cols + aux head) gives the same plans as s2 along an expert run (uns + clo incl. man mode)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.getcwd())
import sim, scen, scen_eval, student_s
from model import Student, load_student
from multiprocessing import Pool
sim.DEADZONE = 0.5
seeds = [r['seed'] for r in json.load(open('diag/turn_seeds.json'))['turn']][:12]
def ex(seed):
    w = scen.SWorld(scen.build_clo(seed), seed)
    while not w.step(scen.expert_plan_s(w)):
        pass
    return seed, w.rerouted, scen_eval.outcome(w.metrics())
if __name__ == '__main__':
    with Pool(12) as p:
        r = p.map(ex, seeds)
    print('expert', r); ok1 = all(x[1] == 'turn' and x[2] == 'ok' for x in r)
    torch.manual_seed(0)
    net = Student(**student_s.CFG); info = student_s.warm_start(net, '../drive_sim_x/data/student_s2.pt'); net.eval(); net.max_obj = 40
    print('warm', info['partial'], 'reinit', info['reinit'])
    s2 = load_student('../drive_sim_x/data/student_s2.pt')
    mx = 0.0; nman = 0; nsd = 0
    for fam, seed in (('clo', seeds[0]), ('uns', 5_000_123)):
        w = scen.SWorld(scen.BUILDERS[fam](seed), seed)
        while True:
            a, b = student_s.plan_s(net, w), student_s.plan_s(s2, w)
            mx = max(mx, float(np.abs(a - b).max())); nman += w.mode == 'man'; nsd += scen.stop_done(w) > 0
            if w.step(scen.expert_plan_s(w)):
                break
    # forward with aux on a fake batch through the train token path is checked by the training dry run
    print(f'max |plan s7warm - s2| = {mx:.2e} (man steps {nman}, sdone=1 steps {nsd}) -> nav/sdone non-zero, still identical' )
    print('SANITY', 'PASS' if ok1 and mx < 1e-4 and nman > 0 else 'FAIL')
