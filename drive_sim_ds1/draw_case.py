"""Draw one student run with ghosts at chosen steps: python draw_case.py COND SLICE SEED CKPT STEP1,STEP2,STEP3 -> png/case_<..>.png"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.abspath(os.path.join(HERE, '..', 'drive_sim_s1'))
sys.path.insert(0, S1); os.chdir(S1); sys.path.insert(0, HERE)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import evalr1, sets_e1, ds_inject, sim, scen, maps
cond, sl, seed, ck, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]), os.path.abspath(os.path.join(HERE, sys.argv[4])), [int(x) for x in sys.argv[5].split(',')]
evalr1._init(); ds_inject.install(cond)
import eval_maps, student_s
from model import load_student
sys.argv = sys.argv[:1]
import importlib.util
spec = importlib.util.spec_from_file_location('dp', os.path.join(HERE, 'draw_png.py'))
S = [x for x in sets_e1.EVAL_R2 if x[0] == sl][0]
net = load_student(ck); sim.DEADZONE = 0.5
if S[2] == 'scen':
    scen.UNS_CTRL13 = S[7]; w = scen.SWorld(scen.BUILDERS[S[3]](seed, held=S[6]), seed)
else:
    eval_maps.DEFENSIVE = 1; w = eval_maps.world(S[3], seed)
src = open(os.path.join(HERE, 'draw_png.py'), encoding='utf-8').read()
ns = dict(math=__import__('math'), np=__import__('numpy'), plt=plt, sim=sim, scen=scen, ds_inject=ds_inject); exec(src[src.index('def box'):src.index('os.makedirs')], ns)
fig, axs = plt.subplots(1, len(steps), figsize=(5 * len(steps), 5.2)); k = 0
for i in range(max(steps) + 1):
    wp = student_s.plan_s(net, w)
    if i in steps:
        ns['snap'](axs[k], w, f'{sl} {seed} {cond} step {i} v={w.ego["v"]:.1f}')
        P = sim.to_world(wp, w.ego['x'], w.ego['y'], w.ego['yaw']); axs[k].plot(P[:, 0], P[:, 1], 'k.-', ms=3, zorder=7); k += 1
    if w.step(wp):
        break
fig.suptitle('student plan = black dots. ORANGE ghost car away, PURPLE ghost parked car, MAGENTA ghost ped, BROWN ghost object', fontsize=8)
fn = f'case_{sl}_{seed}_{cond}.png'; fig.tight_layout(); fig.savefig(os.path.join(HERE, 'png', fn), dpi=90); print(fn)
