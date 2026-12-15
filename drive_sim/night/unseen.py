"""Truly-unseen road types for the overnight evaluation ONLY (never used by gen_g.py / random_map).
yjunc: 3-leg Y junction, arms 120 deg apart (no straight-through movement at all; every move is a left or a right).
five : 5-way junction = 4-way plus a diagonal arm at 45 deg between N and E (two-phase signals; diagonal shares the E-W phase).
Registered into maps.MAPS at import by the night evaluator only."""
import math
import maps
from maps import GMap

D2R = math.pi / 180


def make():
    M = {}
    M['yjunc'] = GMap('yjunc', 'Y자 교차로 (3갈래, 120°)', [dict(c=(0, 0), H=8.0, apps=[
        dict(phi=-90 * D2R, group=1), dict(phi=30 * D2R, group=0), dict(phi=150 * D2R, group=0)])],
        note='unseen: Y junction, 120 deg between arms, stem from the south on its own phase')
    M['five'] = GMap('five', '5갈래 교차로 (대각선 추가)', [dict(c=(0, 0), H=14.0, apps=[
        dict(phi=-math.pi / 2, group=0), dict(phi=math.pi, group=1), dict(phi=math.pi / 2, group=0),
        dict(phi=45 * D2R, group=1), dict(phi=0.0, group=1)])],
        note='unseen: 5-way, extra diagonal NE arm (45 deg) on the E-W phase; big box H 14')
    return M


def register():
    for k, v in make().items():
        maps.MAPS.setdefault(k, v)
