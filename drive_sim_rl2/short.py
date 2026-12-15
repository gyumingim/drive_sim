"""rl2 scenario sources incl. SHORT-START intersection episodes (same simulator, scoring and expert; only the episode window changes).
Short start ('su', 'saw', 'sy5'): the unsignalized junction map is built exactly as usual (training-range, held=False), then
  ego s0 = box0 - 3.5 - U(15, 30)   (15-30 m before the stop line / yield point; box0 - 3.5 is the stop line of stop-controlled approaches)
  ego v0 = U(3, 8) m/s;  warm-up = 50 + U(0, 70) steps (traffic already in motion, random arrival phase; full uns: 120)
  goal   = box1 + 6 m (episode ends ~6 m after the junction box is cleared; full episodes: box1 + 30)
  max_steps = 600 (60 s; full uns: 1000)
Own rng (seed + 81_000) -> the map draws are unchanged.  'su' = natural control mix (allstop 40 % / two-way 60 %), 'saw' = all-way stop forced,
'sy5' = training-range unsignalized Y / 5-way (scen_y5.build_uny).  Full-length sources: 'map' (procedural signalised training maps),
'obs', 'rot', 'clo', 'aly', 'sch' (scen builders, held=False), 'uns' full (only used by sanity/validity).
MIX2: 75 % short-start intersections, 25 % full-length other families (anti-forgetting)."""
import numpy as np
import scen, maps, gen_g, scen_y5

MIX2 = [('su', 0.40), ('saw', 0.20), ('sy5', 0.15), ('map', 0.07), ('obs', 0.04), ('rot', 0.04), ('clo', 0.03), ('aly', 0.04), ('sch', 0.03)]
SHORT = ('su', 'saw', 'sy5')
FULL_OF = dict(su='uns', saw='uns_aw', sy5='uny')   # the same map, full-length window (validity check)


def src_of(seed, mix=MIX2):
    u = np.random.default_rng(seed + 31_337).uniform()
    c = np.cumsum([p for _, p in mix])
    return mix[int(np.searchsorted(c, u * c[-1]))][0]


def build(src, seed):
    """-> SMap or GMap (no world yet)."""
    if src == 'map':
        return maps.random_map(seed)
    base = {'su': 'uns', 'saw': 'uns_aw', 'sy5': 'uny'}.get(src, src)
    if base == 'uny':
        mp = scen_y5.build_uny(seed)
    else:
        old = scen.UNS_CTRL13
        scen.UNS_CTRL13 = 'allstop' if base == 'uns_aw' else ''
        try:
            mp = scen.BUILDERS['uns' if base == 'uns_aw' else base](seed, held=False)
        finally:
            scen.UNS_CTRL13 = old
    if src in SHORT or src == 'uns_aw':
        mp.name = f'{mp.name}_{src}'   # bug guard: student_s caches map tensors by mp.name; su / saw / uns_aw of one seed share the base name
    if src in SHORT:
        g = np.random.default_rng(seed + 81_000)
        ep = mp.paths[mp.ego['route']]
        b0, b1 = ep.marks['box0'], ep.marks['box1']
        mp.ego = dict(mp.ego, s0=float(max(2.0, b0 - 3.5 - g.uniform(15, 30))), v0=float(g.uniform(3, 8)))
        mp.warmup = 50 + int(g.integers(0, 71))
        mp.max_steps = 600
        ep.s_goal = float(b1 + 6.0)
        mp.params = dict(mp.params, short=True, s0=round(mp.ego['s0'], 1), v0=round(mp.ego['v0'], 2), warmup=mp.warmup)
        mp.tags = list(mp.tags) + ['짧은 시작']
    return mp


def make_world(src, seed, dart=0.0):
    mp = build(src, seed)
    if src == 'map':
        return maps.GWorld(mp, seed, dart=dart, pmix=gen_g.PMIX, defensive=True)
    return scen.SWorld(mp, seed, dart=dart)
