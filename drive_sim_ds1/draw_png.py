"""Physical-sense pictures: one EVAL-R2 run per slice type with D-all ghosts (expert driving), snapshots at 3 times.
python draw_png.py -> png/<slice>_<seed>.png (+ png/index.html)"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.abspath(os.path.join(HERE, '..', 'drive_sim_s1'))
sys.path.insert(0, S1); os.chdir(S1); sys.path.insert(0, HERE)
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import evalr1, sets_e1, ds_inject, sim, scen, maps
evalr1._init(); ds_inject.install('D-all')
import eval_maps


def box(ax, x, y, yaw, L, W, **kw):
    c, s = math.cos(yaw), math.sin(yaw)
    P = np.array([[x + c * a * L / 2 - s * b * W / 2, y + s * a * L / 2 + c * b * W / 2] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))])
    ax.fill(P[:, 0], P[:, 1], **kw)


def snap(ax, w, title):
    paths = w.mp.paths if isinstance(w, scen.SWorld) else w.mp.routes
    for P in paths:
        ax.plot(P.pts[:, 0], P.pts[:, 1], color='#ccc', lw=0.6, zorder=1)
    ax.plot(w.route.pts[:, 0], w.route.pts[:, 1], color='#f99', lw=1.5, zorder=2)
    if isinstance(w, scen.SWorld):
        for o in w.statics:
            box(ax, o['p'][0], o['p'][1], o['yaw'], max(o['L'], 0.4), max(o['W'], 0.4), color=('#b5651d' if o.get('ghost') else '#888'), alpha=0.9 if o.get('ghost') else 0.5, zorder=3)
        cws = [(np.asarray(c['c']), np.asarray(c['along']), c['half']) for c in w.mp.crosswalks]
    else:
        cws = [w.cw(a) for a in w.mp.A]
    for c, al, half in cws:
        q = np.array([c - half * np.asarray(al), c + half * np.asarray(al)]); ax.plot(q[:, 0], q[:, 1], color='#4a4', lw=3, alpha=0.4, zorder=2)
    for c in w.cars:
        box(ax, c['p'][0], c['p'][1], c['yaw'], sim.CAR_L, sim.CAR_W, color='#36c', zorder=4)
    for p in w.peds:
        ax.plot(p['p'][0], p['p'][1], 'o', color='#080', ms=4, zorder=5)
    D = w._ds
    for c in D['cars']:
        box(ax, c['p'][0], c['p'][1], c['yaw'], sim.CAR_L, sim.CAR_W, color='#f80', zorder=4)
    for c in D['park']:
        box(ax, c['p'][0], c['p'][1], c['yaw'], sim.CAR_L, sim.CAR_W, color='#a3c', zorder=4)
    for pd in D['peds']:
        p, _ = ds_inject._ped_state(pd, w.t); a = pd['c'] - pd['L'] / 2 * pd['u']; b = pd['c'] + pd['L'] / 2 * pd['u']
        ax.plot([a[0], b[0]], [a[1], b[1]], color='#e0e', lw=0.8, ls=':', zorder=3); ax.plot(p[0], p[1], 'o', color='#e0e', ms=5, zorder=5)
    seen = {c['id'] for c in w.perc_cars if c.get('ghost')} | {p['id'] for p in w.perc_peds if p.get('ghost')}
    e = w.ego; box(ax, e['x'], e['y'], e['yaw'], sim.CAR_L, sim.CAR_W, color='#e00', zorder=6)
    ax.add_patch(plt.Circle((e['x'], e['y']), 90, fill=False, ls='--', color='#e00', lw=0.5))
    ax.set_aspect('equal'); ax.set_xlim(e['x'] - 60, e['x'] + 60); ax.set_ylim(e['y'] - 60, e['y'] + 60)
    ax.set_title(f'{title}  t={w.t:.1f}s  ghosts seen now {len(seen)}', fontsize=8); ax.tick_params(labelsize=6)


os.makedirs(os.path.join(HERE, 'png'), exist_ok=True)
pick = ['obs_h', 'uns_t', 'uns_aw', 'rot_h', 'clo_t', 'aly_h', 'sch_t', 'sig_tee', 'sig_double', 'new_yjunc', 'new_five']
files = []
for sl, fam, kind, what, s0, n, held, ctrl in sets_e1.EVAL_R2:
    if sl not in pick:
        continue
    seed = s0 + 5
    if kind == 'scen':
        scen.UNS_CTRL13 = ctrl; sim.DEADZONE = 0.5
        w = scen.SWorld(scen.BUILDERS[what](seed, held=held), seed); plan = lambda w: scen.expert_plan_s(w)
    else:
        sim.DEADZONE = 0.5; eval_maps.DEFENSIVE = 1
        w = eval_maps.world(what, seed); plan = lambda w: maps.expert_plan_g(w)
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    k = 0; T = [0, 60, 140]
    for i in range(max(T) + 1):
        if i in T:
            snap(axs[k], w, f'{sl} seed {seed}'); k += 1
        if w.step(plan(w)):
            for j in range(k, 3):
                snap(axs[j], w, f'{sl} seed {seed} (end)')
            break
    scen.UNS_CTRL13 = ''
    fig.suptitle('red = ego (dashed: 90 m view), pink line = ego route, blue = real cars, green dots = real peds, grey = statics/buildings, '
                 'ORANGE = ghost car driving away, PURPLE = ghost parked car, MAGENTA = ghost pedestrian (dotted = its walk), BROWN = ghost object', fontsize=8)
    f = f'{sl}_{seed}.png'; fig.tight_layout(); fig.savefig(os.path.join(HERE, 'png', f), dpi=90); plt.close(fig); files.append(f)
    print(f, flush=True)
open(os.path.join(HERE, 'png', 'index.html'), 'w', encoding='utf-8').write('<html><meta charset="utf-8"><body><h3>ds1 방해물 장면 (선생님 운전, D-all)</h3>' + ''.join(f'<p>{f}<br><img src="{f}" width="1200"></p>' for f in files) + '</body></html>')
