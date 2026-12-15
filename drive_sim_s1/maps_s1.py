"""s1: procedural SIGNALISED Y (3 arms) and 5-way junctions for TRAINING (decisions.md section 2).
Held-out EVAL layouts (drive_sim/night/unseen.py) are excluded:
  yjunc = symmetric 120 deg Y (stem on its own phase), H 8;  five = orthogonal 4-way + 45 deg diagonal (on a neighbour's phase), H 14.
Here: y    = stem + two arms at +-U(100,145) deg from the stem, redrawn if BOTH are in 115-125 deg; stem group 1, arms group 0.
      five = 4 arms (0, 90+sk, 180, 270+sk; sk U(-8,8)) + a diagonal at U(28,62) deg (40-50 redrawn) between the 0 and 90+sk arms;
             opposite arms share a phase; the diagonal shares the phase of one neighbouring arm (50/50).
Same lane width / pocket / taper ranges and random rotation as maps.random_map; box H from the random_map skew rule.
maps.py itself is NOT modified (the evaluator imports it)."""
import math
import numpy as np
import maps
from maps import GMap, D2R
from sim import wrap

KINDS = ('y', 'five')


def layout(seed):
    """the random draws only (no GMap): dict(kind, rel_deg, groups, lo, pocket, taper, rot, H, min_gap_deg)."""
    g = np.random.default_rng(int(seed) + 8_181_818)
    kind = 'y' if g.uniform() < 0.5 else 'five'
    lo = float(g.uniform(3.2, 3.9)); pocket = float(g.uniform(28, 50)); taper = float(g.uniform(9, 14))
    rot = float(g.uniform(-math.pi, math.pi)); rh = 1.5 * lo
    if kind == 'y':
        while True:
            a1, a2 = float(g.uniform(100, 145)), float(g.uniform(100, 145))
            if not (115 <= a1 <= 125 and 115 <= a2 <= 125):
                break
        rel = [0.0, a1, -a2]; groups = [1, 0, 0]
    else:
        sk = float(g.uniform(-8, 8))
        while True:
            dg = float(g.uniform(28, 62))
            if not 40 <= dg <= 50:
                break
        side = int(g.uniform() < 0.5)          # 0: diagonal shares the 0-deg arm's phase (group 0); 1: the (90+sk) arm's (group 1)
        rel = [0.0, 90.0 + sk, 180.0, 270.0 + sk, dg]; groups = [0, 1, 0, 1, side]
    ph = sorted(r % 360.0 for r in rel)
    gaps = [(ph[(i + 1) % len(ph)] - ph[i]) % 360.0 for i in range(len(ph))]
    mg = min(gaps)
    H = max(rh + 1.75, rh / math.tan(mg * D2R / 2) + 2.0)
    return dict(kind=kind, rel_deg=rel, groups=groups, lo=lo, pocket=pocket, taper=taper, rot=rot, H=H, min_gap_deg=mg, gaps_deg=sorted(gaps))


def random_map_s1(seed):
    L = layout(seed)
    kw = dict(lo=L['lo'], pocket=L['pocket'], taper=L['taper'])
    js = [dict(c=(0, 0), H=L['H'], apps=[dict(phi=float(wrap(r * D2R + L['rot'])), group=gr, **kw) for r, gr in zip(L['rel_deg'], L['groups'])])]
    mp = GMap(f'procs1_{seed}', f'procedural sig {L["kind"]}', js, links=[], max_steps=600, warmup=40, note=L['kind'])
    mp.s1_layout = L
    return mp
