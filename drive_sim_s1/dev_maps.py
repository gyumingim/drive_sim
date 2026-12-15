"""e1 DEV only: training-range SIGNALISED Y (3-leg) and 5-way junction maps for developing the same-phase yield rule.
The held-out EVAL layouts (yjunc: arms -90/30/150 deg H 8; five: 4-way + diagonal at 45 deg, H 14) are excluded:
Y = stem + two arms at +-U(100,145) deg from the stem, symmetric 115-125 (both) redrawn; 5-way diagonal U(28,62) deg with 40-50 excluded;
random rotation, H drawn. Own rng (seed + 81_000)."""
import math
import numpy as np
from maps import GMap

D2R = math.pi / 180


def make_y5(seed):
    g = np.random.default_rng(seed + 81_000)
    rot = float(g.uniform(-math.pi, math.pi))
    if g.uniform() < 0.5:
        while True:
            a1, a2 = float(g.uniform(100, 145)), float(g.uniform(100, 145))
            if not (115 <= a1 <= 125 and 115 <= a2 <= 125):
                break
        H = float(g.uniform(7.0, 10.5))
        apps = [dict(phi=rot, group=1), dict(phi=rot + a1 * D2R, group=0), dict(phi=rot - a2 * D2R, group=0)]
        kind = 'y'
    else:
        sk = float(g.uniform(-8, 8)) * D2R
        while True:
            dg = float(g.uniform(28, 62))
            if not 40 <= dg <= 50:
                break
        H = float(g.uniform(11.0, 15.5))
        apps = [dict(phi=rot - math.pi / 2, group=0), dict(phi=rot + math.pi + sk, group=1), dict(phi=rot + math.pi / 2, group=0),
                dict(phi=rot + dg * D2R, group=1), dict(phi=rot + sk, group=1)]
        kind = 'five'
    return GMap(f'devy5_{seed}', f'dev {kind}', [dict(c=(0, 0), H=H, apps=apps)], note=kind)
