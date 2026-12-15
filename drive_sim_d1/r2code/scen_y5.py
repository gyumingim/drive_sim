"""rl2: TRAINING-RANGE unsignalized Y (3-leg) and 5-way junctions ('uny'), built with the same machinery as scen.build_uns
(junction_paths, corner buildings, stop signs, crosswalks, SWorld). SMap.fam = 'uns' (so data/tokens treat it as an unsignalized junction).
Held-out EVAL layouts are NOT reproduced: EVAL-R1 'unseen' = signalised GMaps yjunc (arms -90/30/150 deg, H 8) and five (diagonal 45 deg, H 14).
Here: Y = stem + two arms at +-U(100,145) deg from the stem (asymmetric; |a| in 115-125 for BOTH arms is redrawn so the exact symmetric 120 deg Y
is excluded), 5-way = 4 arms (skew U(-8,8)) + a diagonal at U(28,62) deg (40-50 excluded) between two neighbours; random rotation; unsignalized
(allstop 50 % / twoway 50 %, major = the most opposite arm pair). Own rng (seed + 72_000)."""
import math
import numpy as np
import scen
from scen import Arm, junction_paths, junction_draw, S, SMap, Path, unit, lnorm, _cw, _lanes_add, RES, wrap

D2R = math.pi / 180


def _angles(g):
    if g.uniform() < 0.5:
        while True:
            a1, a2 = float(g.uniform(100, 145)), float(g.uniform(100, 145))
            if not (115 <= a1 <= 125 and 115 <= a2 <= 125):
                break
        return 'y', [0.0, a1 * D2R, -a2 * D2R]
    sk = float(g.uniform(-8, 8)) * D2R
    while True:
        dg = float(g.uniform(28, 62))
        if not 40 <= dg <= 50:
            break
    return 'five', [0.0, math.pi / 2 + sk, math.pi, 3 * math.pi / 2 + sk, dg * D2R]


def build_uny(seed, held=False):
    assert not held, 'uny is training-range only'
    g = np.random.default_rng(seed + 72_000)
    lw = float(g.uniform(3.3, 3.8)); sb = float(g.uniform(3.2, 7.0))
    ctrl = 'allstop' if g.uniform() < 0.5 else 'twoway'
    kind, rel = _angles(g)
    rot = float(g.uniform(-math.pi, math.pi))
    phis = sorted([float(wrap(r + rot)) % (2 * math.pi) for r in rel])
    gaps = [(phis[(i + 1) % len(phis)] - phis[i]) % (2 * math.pi) for i in range(len(phis))]
    mn = min(gaps)
    H = max(lw + 2.5, (2 * lw + 2.0) / (2 * math.sin(mn / 2)) + 1.0)
    # major pair = the two arms closest to straight through (angle difference closest to pi)
    best, major = 9.0, (0, 1)
    for i in range(len(phis)):
        for j in range(i + 1, len(phis)):
            d = abs(abs(wrap(phis[i] - phis[j])) - math.pi)
            if d < best:
                best, major = d, (i, j)
    arms = [Arm(i, (0, 0), phis[i], 70.0, lw, H, minor=(ctrl == 'twoway' and i not in major)) for i in range(len(phis))]
    paths = []
    by = junction_paths(arms, ctrl, paths, H)
    spawns = []
    for a in arms:
        ids = [p.id for (i, _), p in by.items() if i == a.i]
        tw = [1.0 if paths[i].turn == 1 else 0.6 for i in ids]
        spawns.append(dict(routes=ids, w=tw, fill=45, rate=0.5 if a.minor else 1.0))
    statics = []
    for ia in range(len(arms)):
        a, b = arms[ia], arms[(ia + 1) % len(arms)]
        if (b.phi - a.phi) % (2 * math.pi) > math.pi * 0.9 or (b.phi - a.phi) % (2 * math.pi) < 70 * D2R:
            continue
        ua, na = unit(a.phi), lnorm(a.phi); nb = lnorm(b.phi)
        dA = lw + sb; La, Da = float(g.uniform(12, 20)), float(g.uniform(10, 16))
        for t0 in np.arange(dA, 60.0, 0.5):
            cs = [(dA + 0.01 + dd) * na + tt * ua for tt in (t0, t0 + La) for dd in (0.0, Da)]
            if all(-(q @ nb) >= dA for q in cs):
                cen = (dA + Da / 2) * na + (t0 + La / 2) * ua
                statics.append(S('wall', cen, a.phi, La, Da, block=True, occl=True, h=float(g.uniform(6, 11))))
                break
    for a in arms:
        if ctrl == 'allstop' or a.minor:
            p, h = a.at(H + 3.5, 0.5 * a.lw + lw / 2 + 0.9)
            statics.append(S('stop', p, h + math.pi, 0.3, 0.3, block=False))
    crosswalks = []
    for a in arms:
        p, h = a.at(H + 1.5)
        crosswalks.append(_cw(p, lnorm(h), lw + 1.5))
    lanes = []
    for a in arms:
        _lanes_add(lanes, a.lane_in(), 0); _lanes_add(lanes, a.lane_out(), 2)
    for p in paths:
        _lanes_add(lanes, p.pts[int(p.marks['box0'] / RES):int(p.marks['box1'] / RES) + 1], 1)
    if ctrl == 'twoway' and g.uniform() < 0.55:
        cand = [p for (i, j), p in by.items() if arms[i].minor]
    elif ctrl == 'twoway' and g.uniform() < 0.4:
        cand = [p for (i, j), p in by.items() if not arms[i].minor and p.turn == 0]
    else:
        cand = []
    cand = cand or list(by.values())
    base = cand[int(g.integers(len(cand)))]
    ep = Path(base.pts, len(paths), zones=base.zones, turn=base.turn, marks=base.marks, goal=base.s_goal, lane=base.lane, name='ego ' + base.name)
    paths.append(ep)
    a_ego = arms[base.lane[1]]
    sub = '4방향 일시정지' if ctrl == 'allstop' else ('일시정지(부도로)' if a_ego.minor else ('비보호 좌회전' if base.turn == 0 else '우선도로'))
    tags = ['무신호 교차로', sub, ['좌회전', '직진', '우회전'][base.turn], 'Y자(학습)' if kind == 'y' else '5갈래(학습)']
    draw = junction_draw(arms, H, lw, ctrl)
    ego = dict(route=ep.id, s0=float(g.uniform(12, 30)), v0=float(g.uniform(4, 8)))
    prm = dict(lw=round(lw, 2), ctrl=ctrl, legs=len(arms), kind=kind, H=round(H, 2), rel_deg=[round(r / D2R, 1) for r in rel], uny=True)
    return SMap(f'uny_{seed}', 'uns', f'무신호 {"Y자" if kind == "y" else "5갈래"} 교차로 (학습 범위)', paths, lanes, statics, spawns, ego, draw,
                crosswalks=crosswalks, max_steps=1000, warmup=120, density=(0.03, 0.07), ped_rate=(0.0, 0.05), held=False, tags=tags, rude=0.04,
                params=prm)
