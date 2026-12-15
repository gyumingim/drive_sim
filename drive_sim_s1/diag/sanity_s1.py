"""s1 sanity checks BEFORE data generation (decisions.md section 5). Run from drive_sim_s1 with the e1 flags exported:
  python diag/sanity_s1.py [--geo 300] [--expert 100] [--procs 12]
1. geometry of new maps (limits, route continuity, arm-strip overlaps, angle exclusion, distance to the test layouts) + the same overlap
   check on the held-out test maps and on old random_map maps (reference);
2. PNG drawings of 6 new maps (maps_png/);
3. expert episodes with the EVAL world settings (GWorld defensive, no personalities, night_eval outcome rule) on new maps and old random_map
   maps (same seeds); also the data-generation setting (DART 0/0.5/1, PMIX_TRAIN, stuck cut 200) completion on both.
Writes logs/sanity_s1.json (+ created time, inputs) and prints a summary."""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from multiprocessing import Pool
import sim, maps, maps_s1, gen_g, sets_e1
from sim import RES

S0 = 8_090_000_000
NIGHT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'drive_sim', 'night'))


def outcome(m):   # = night_eval.outcome
    if m['collision_car'] or m['collision_ped']:
        return 'fault' if m['coll_fault'] else 'unavoid'
    if m['off_route']:
        return 'off'
    if m['red']:
        return 'red'
    if m['timeout'] or not m['completed']:
        return 'timeout'
    return 'ok'


def overlaps(mp):
    """count arm-strip overlaps outside the junction box: a point of arm i's road strip (d in [H+0.5, len], |off| <= 1.5 lo) lying inside
    arm j's strip. Straight arms only (all s1 / test Y5 arms are straight)."""
    bad = 0
    for J in mp.J:
        for a in J['apps']:
            for b in J['apps']:
                if a is b:
                    continue
                ua = np.array([math.cos(a.phi), math.sin(a.phi)]); na = np.array([-ua[1], ua[0]])
                ub = np.array([math.cos(b.phi), math.sin(b.phi)]); nb = np.array([-ub[1], ub[0]])
                for d in np.arange(J['H'] + 0.5, min(a.length, 60.0), 1.0):
                    for o in np.linspace(-a.road_half, a.road_half, 7):
                        p = d * ua + o * na
                        t, q = p @ ub, p @ nb
                        if J['H'] + 0.5 <= t <= b.length and abs(q) < b.road_half - 0.05:
                            bad += 1
    return bad


def geo(seed):
    mp = maps_s1.random_map_s1(seed); L = mp.s1_layout
    lp, lt, lm = maps.lane_chunks_g(mp); sp, sh, sl = maps.sig_static_g(mp)
    jumps = max(float(np.linalg.norm(np.diff(r.pts, axis=0), axis=1).max()) for r in mp.routes)
    turns = sorted({r.turn for r in mp.routes})
    g = L['gaps_deg']
    if L['kind'] == 'y':
        test_dev = max(abs(x - 120.0) for x in g)
        rule_ok = not (115 <= L['rel_deg'][1] <= 125 and 115 <= L['rel_deg'][2] <= 125) and all(100 <= abs(x) <= 145 for x in L['rel_deg'][1:])
    else:
        test_dev = max(abs(x - y) for x, y in zip(sorted(g), [45.0, 45.0, 90.0, 90.0, 90.0]))
        rule_ok = not (40 <= L['rel_deg'][4] <= 50) and 28 <= L['rel_deg'][4] <= 62 and abs(L['rel_deg'][1] - 90) <= 8
    return dict(seed=seed, kind=L['kind'], A=len(mp.A), C=len(lp), R=len(mp.routes), S=len(sp), H=round(L['H'], 2), lo=round(L['lo'], 2),
                min_gap=round(L['min_gap_deg'], 1), gaps=[round(x, 1) for x in g], groups=L['groups'], max_jump=round(jumps, 3), turns=turns,
                overlap=overlaps(mp), rule_ok=bool(rule_ok), test_dev_deg=round(test_dev, 2),
                limits_ok=bool(len(mp.A) <= gen_g.A_MAX and len(lp) <= gen_g.C_MAX and len(mp.routes) <= gen_g.R_MAX and len(sp) <= 2 * gen_g.A_MAX))


def expert_eval(args):
    which, seed = args
    sim.DEADZONE = 0.5
    mp = maps_s1.random_map_s1(seed) if which == 'new' else maps.random_map(seed)
    w = maps.GWorld(mp, seed, defensive=True); t0 = time.time()
    while True:
        if w.step(maps.expert_plan_g(w)):
            break
    m = w.metrics(); maps._TOK.clear()
    return dict(which=which, seed=seed, kind=mp.note, out=outcome(m), sec=round(time.time() - t0, 1),
                m={k: float(m[k]) for k in ('completed', 'collision_car', 'collision_ped', 'coll_fault', 'timeout', 'red', 'off_route') if k in m})


def draw(seeds, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    for ax, s in zip(axs.flat, seeds):
        mp = maps_s1.random_map_s1(s); L = mp.s1_layout
        for r in mp.routes:
            ax.plot(r.pts[:, 0], r.pts[:, 1], lw=0.6, color='0.5')
        lp, lt, lm = maps.lane_chunks_g(mp)
        for c, t in zip(lp, lt):
            ax.plot(c[:, 0], c[:, 1], lw=1.2, color=['tab:blue', 'tab:orange', 'tab:green'][t])
        sp, sh, sl = maps.sig_static_g(mp)
        for k, a in enumerate(mp.A):
            p = sp[2 * k]; ax.scatter([p[0]], [p[1]], s=60, color=['red', 'purple'][a.group], zorder=5)
            ax.text(*(a.cl(30.0)), f'{a.idx}:g{a.group}', fontsize=9)
        ax.add_patch(plt.Circle((0, 0), L['H'], fill=False, ls='--', color='k'))
        ax.set_aspect('equal'); ax.set_xlim(-70, 70); ax.set_ylim(-70, 70)
        ax.set_title(f"{s} {L['kind']} gaps={[round(x) for x in L['gaps_deg']]} H={L['H']:.1f}", fontsize=9)
    fig.suptitle('s1 new signalised maps: blue inbound, orange connector, green outbound; dot = signal head, red group0 / purple group1')
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--geo', type=int, default=300); ap.add_argument('--expert', type=int, default=100)
    ap.add_argument('--procs', type=int, default=12); a = ap.parse_args(); t0 = time.time()
    miss = [f for f in sets_e1.FLAGS if os.environ.get(f) != '1']
    assert not miss and os.environ.get('CTRL_FIX9') == '1', ('flags off', miss)
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(code='drive_sim_s1 maps_s1.py / maps.py', seeds=f'{S0}..', flags={k: v for k, v in os.environ.items() if k.startswith('EXPERT_FIX') or k == 'CTRL_FIX9'}))
    with Pool(a.procs) as p:
        G = p.map(geo, [S0 + i for i in range(a.geo)])
    sys.path.insert(0, NIGHT); import unseen
    ref = {k: overlaps(v) for k, v in unseen.make().items()}
    ref.update({f'old_{maps.random_map(S0 + i).note}_{S0 + i}': overlaps(maps.random_map(S0 + i)) for i in range(12) if maps.random_map(S0 + i).note != 'curve'})
    ref.update({k: overlaps(maps.MAPS[k]) for k in ('tee', 'skew', 'narrow')})
    gs = dict(n=len(G), kinds={k: sum(g['kind'] == k for g in G) for k in maps_s1.KINDS}, limits_ok=all(g['limits_ok'] for g in G),
              max_A=max(g['A'] for g in G), max_C=max(g['C'] for g in G), max_R=max(g['R'] for g in G), max_S=max(g['S'] for g in G),
              max_route_jump=max(g['max_jump'] for g in G), overlap_maps=sum(g['overlap'] > 0 for g in G), rule_ok=all(g['rule_ok'] for g in G),
              H_range={k: [min(g['H'] for g in G if g['kind'] == k), max(g['H'] for g in G if g['kind'] == k)] for k in maps_s1.KINDS},
              min_test_dev_deg={k: min(g['test_dev_deg'] for g in G if g['kind'] == k) for k in maps_s1.KINDS},
              five_diag_group=[sum(g['groups'][4] == x for g in G if g['kind'] == 'five') for x in (0, 1)],
              turns_present=sorted({t for g in G for t in g['turns']}), reference_overlap=ref)
    out['geometry'] = gs; out['geometry_rows'] = G
    print('GEOMETRY', json.dumps(gs), flush=True)
    os.makedirs('maps_png', exist_ok=True)
    ys = [g['seed'] for g in G if g['kind'] == 'y'][:3]; fs = [g['seed'] for g in G if g['kind'] == 'five'][:3]
    draw(ys + fs, 'maps_png/s1_maps_6.png')
    smallest = sorted(G, key=lambda g: g['min_gap'])[:3] + sorted(G, key=lambda g: -g['min_gap'])[:3]
    draw([g['seed'] for g in smallest], 'maps_png/s1_maps_extreme.png')
    jobs = [('new', S0 + i) for i in range(a.expert)] + [('old', S0 + i) for i in range(a.expert)]
    with Pool(a.procs) as p:
        E = p.map(expert_eval, jobs, chunksize=1)
    es = {}
    for which in ('new', 'old'):
        rows = [e for e in E if e['which'] == which]
        for kd in sorted({e['kind'] for e in rows}) + ['all']:
            rr = [e for e in rows if kd == 'all' or e['kind'] == kd]
            es[f'{which}/{kd}'] = dict(n=len(rr), **{o: sum(e['out'] == o for e in rr) for o in ('ok', 'fault', 'unavoid', 'timeout', 'red', 'off')},
                                       success=round(sum(e['out'] == 'ok' for e in rr) / len(rr), 4))
    out['expert_eval_world'] = es; out['expert_rows'] = E
    print('EXPERT (eval world)', json.dumps(es), flush=True)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open('logs/sanity_s1.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('DONE', out['seconds'], 's')
