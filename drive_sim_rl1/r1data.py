"""r1: data inventory + per-file loading with EXPLICIT per-file flags (no file-order rules), sample weights identical to the s12 recipe
(train_s.py + common_s8.sh W: upweight 5, man 6, borrow 6, w_cap 8, w_total_cap 6, man_cap 150, drop_ambig, drop_old_man, drop_old_src obs,
zero_old_stop, label wps_fix11 where present), and scene-tag buckets for the share sampler.
Weight-0 samples are dropped at load time (they can never be drawn and add no loss)."""
import json, os, time
import numpy as np
import scen, train_g, train_s

S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
FAMS = ['map'] + list(scen.FAMILIES)          # src -1 -> 'map'
UNS, CLO, OBS = scen.FAMILIES.index('uns'), scen.FAMILIES.index('clo'), scen.FAMILIES.index('obs')

# (relative path, stale_obs, old_man, in_s12)   stale_obs / old_man = the s12 recipe's file-index rules (--old_files 9, --drop_old_man 12)
FILES = [(f'drive_sim/data/r4_d{i}.npz', True, True, True) for i in range(3)] + \
        [(f'drive_sim_x/data/s1_d{i}.npz', True, True, True) for i in range(3)] + \
        [(f'drive_sim_x/data/s2_d{i}.npz', True, True, True) for i in range(3)] + \
        [(f'drive_sim_x/data/s3_d{i}.npz', False, True, True) for i in range(3)] + \
        [(f'drive_sim_x5/data/s4_d{i}.npz', False, False, True) for i in range(3)] + \
        [('drive_sim_x6/data/s5_d1.npz', False, False, True), ('drive_sim_x6/data/s5_d2.npz', False, False, False)] + \
        [(f'drive_sim_x7/data/s6_d{i}.npz', False, False, i < 3) for i in range(4)] + \
        [('drive_sim_x8/data/s7_d0.npz', False, False, True), ('drive_sim_x8/data/s7s0_d1.npz', False, False, False),
         ('drive_sim_x8/data/s7s0_d2.npz', False, False, False), ('drive_sim_x8/data/s7s1_d1.npz', False, False, True),
         ('drive_sim_x8/data/s7s1_d2.npz', False, False, True), ('drive_sim_x9/data/s8s0_d1.npz', False, False, True),
         ('drive_sim_x9/data/s8s1_d1.npz', False, False, False)] + \
        [(f'drive_sim_x10/data/{n}.npz', False, False, True) for n in ('c10_d0', 'c10_d1', 'c10_e0')] + \
        [('drive_sim_x11/data/c11_d0.npz', False, False, True), ('drive_sim_x11/data/c11_x1.npz', False, False, False),
         ('drive_sim_x11/data/c11_x2.npz', False, False, False)] + \
        [(f'drive_sim_x12/data/{n}.npz', False, False, True) for n in ('c12_d0', 'c12_u0', 'c12_u1')] + \
        [('drive_sim_x13/data/c13_a0.npz', False, False, True), ('drive_sim_x13/data/p0_fresh.npz', False, False, False)] + \
        [('drive_sim_x15/data/h15_a.npz', False, False, True), ('drive_sim_x15/data/h15_b.npz', False, False, True)]
S12_RECENT = ['c11_d0', 'c10_e0', 'c12_d0', 'c12_u0', 'c12_u1', 'c13_a0', 'h15_a', 'h15_b']   # run_c15.sh ARM=H, --recent 8
S12_SRC_MULT = dict(rot=0.9469, uns=1.2189, obs=0.9490, clo=0.6122, aly=0.9972, sch=0.9350)

BUCKETS = ['map/other', 'rot/other', 'uns/ovs', 'uns/aw', 'uns/launch', 'uns/other', 'obs/other', 'clo/turn', 'clo/ovs', 'clo/postturn',
           'clo/other', 'aly/other', 'sch/other', 'obs/dag'] + [f + '/cdag' for f in ['map'] + list(scen.FAMILIES)]   # rl1: control-arm DAgger (r2 drives)   # r2: + obs/dag (obstacle DAgger driven by r1b, drive_sim_r2/data/r2o_d*)
# r2 new files: (rel, stale_obs, old_man, in_s12, dag)  -> all their obs samples go to bucket obs/dag
R2_FILES = [(f'drive_sim_r2/data/r2o_d{k}.npz', False, False, False, True) for k in range(3)]
CTL_FILE = lambda k: (f'drive_sim_rl1/data/ctl_d{k}.npz', False, False, False, 'ctl')   # rl1 control arm: every sample -> '<family>/cdag'
BIDX = {b: i for i, b in enumerate(BUCKETS)}
KEEP = train_g.SAMPLE + ['wps', 'episode', 'src', 'man', 'nav', 'sdone']


def uns_allstop(seed, allway13):
    """training-range uns builder (all versions x..x15): rng(seed+32000) draws lw, skew, setback, then ctrl ('allstop' if u < 0.4);
    ALLWAY13 files: rng(seed+62000) u < 0.75 forces allstop."""
    g = np.random.default_rng(int(seed) + 32_000); u = g.uniform(size=4)
    aw = u[3] < 0.4
    if allway13 and np.random.default_rng(int(seed) + 62_000).uniform() < 0.75:
        aw = True
    return aw


def load_file(rel, stale_obs, old_man, rng_seed=7, dag=False):
    f = os.path.join(S, rel); p = np.load(f); n = len(p['wps']); info = {}
    ip = f[:-4] + '_info.json'
    if os.path.exists(ip):
        info = json.load(open(ip, encoding='utf-8'))
    new = 'obj_m' in p.files
    lab = 'wps_fix11' if 'wps_fix11' in p.files else 'wps'
    d = {}
    for k in train_g.SAMPLE + ['episode']:
        d[k] = p[k]
    d['wps'] = p[lab]
    d['src'] = p['src'] if new else np.full(n, -1, np.int8)
    d['man'] = p['man'] if new else np.zeros(n, np.int8)
    d['sdone'] = p['sdone'] if 'sdone' in p.files else np.zeros(n, np.float32)
    d['nav'] = p['nav'] if 'nav' in p.files else np.zeros((n, 7), np.float32)
    has_sd = 'sdone' in p.files; lab_new = lab == 'wps_fix11'
    om = p['obj_m'] if new else None
    # ---- weights (s12 recipe, same order as train_s.py) ----
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, 1, 2), np.float32), d['wps']], 1), axis=1), axis=-1).sum(-1)
    v = d['ego'][:, 3]; src = d['src']; stopd = d['stopd']; cmd = d['cmd']; man = d['man']
    sm = (np.abs(v) < 0.5) & (plen > 3.0)
    turn = (man > 0) | (cmd == scen.CMD_UTURN)
    borrow = (src == OBS) & (np.abs(d['wps'][:, :, 1]).max(1) > 1.0)
    sw = np.minimum(np.where(sm, 5.0, 1.0) * np.where(turn, 6.0, 1.0), 8.0)
    w = (sw * np.where(borrow, 6.0, 1.0)).astype(np.float32)
    uc = np.isin(src, [UNS, CLO])
    cnt = {}
    if not has_sd:
        amb = uc & (stopd > -1) & (stopd < 3) & (np.abs(v) < 0.8) & (cmd != scen.CMD_UTURN); cnt['ambig'] = int((amb & (w > 0)).sum()); w[amb] = 0
    if old_man:
        dead = man > 0; cnt['old_man'] = int((dead & (w > 0)).sum()); w[dead] = 0
    if stale_obs:
        dead = src == OBS; cnt['stale_obs'] = int((dead & (w > 0)).sum()); w[dead] = 0
    mi = np.where((man > 0) & (w > 0))[0]
    if len(mi):   # man cap 150 per episode
        key = d['episode'][mi].astype(np.int64)
        o = np.lexsort((np.random.default_rng(rng_seed).random(len(mi)), key)); ks = key[o]
        first = np.r_[0, np.where(np.diff(ks) != 0)[0] + 1]; rank = np.arange(len(ks)) - np.repeat(first, np.diff(np.r_[first, len(ks)]))
        dead = mi[o[rank >= 150]]; cnt['man_cap'] = len(dead); w[dead] = 0
    w = np.minimum(w, 6.0)
    if not lab_new:   # zero_old_stop
        dead = uc & (man == 0) & (cmd != scen.CMD_UTURN) & (d['sdone'] < 0.5) & (stopd > -1.5) & (stopd < 3.0)
        cnt['old_stop'] = int((dead & (w > 0)).sum()); w[dead] = 0
    # ---- scene tags -> bucket ----
    fam = np.where(src < 0, 0, src.astype(np.int64) + 1)
    base = uc & (man == 0) & (cmd != scen.CMD_UTURN) & (d['sdone'] < 0.5)
    ovs = base & (stopd > -1.5) & (stopd < 0.6) & (plen < 0.5)
    ep = d['episode']; brk = np.r_[True, ep[1:] != ep[:-1]]
    cs = np.cumsum(turn.astype(np.int64)); start = np.maximum.accumulate(np.where(brk, np.arange(n), 0))
    before = cs - turn.astype(np.int64)   # turn samples strictly before this one (incl. other episodes)
    seen_turn = (before - (cs[start] - turn[start].astype(np.int64))) > 0
    postturn = (src == CLO) & (man == 0) & (cmd != scen.CMD_UTURN) & seen_turn & (stopd > -1.5) & (stopd < 20) & (d['sdone'] < 0.5)
    zone = (src == UNS) & (man == 0) & (stopd > -1.5) & (stopd < 3.0) & (np.abs(v) < 1.5)
    aw_ep = np.zeros(n, bool)
    if (src == UNS).any():
        a13 = bool(info.get('allway13'))
        ue = np.unique(ep[src == UNS]); awset = {int(e) for e in ue if uns_allstop(e, a13)}
        aw_ep = (src == UNS) & np.isin(ep, np.array(sorted(awset), dtype=np.int64))
    b = np.array([BIDX[f + '/other'] for f in FAMS], np.int8)[fam]
    b[(src == UNS) & zone & ~aw_ep] = BIDX['uns/launch']
    b[(src == UNS) & zone & aw_ep] = BIDX['uns/aw']
    b[postturn] = BIDX['clo/postturn']
    b[ovs & (src == UNS)] = BIDX['uns/ovs']; b[ovs & (src == CLO)] = BIDX['clo/ovs']
    b[turn & (src == CLO)] = BIDX['clo/turn']
    if dag == 'ctl':
        b = np.array([BIDX[f + '/cdag'] for f in FAMS], np.int8)[fam]
    elif dag:
        b[src == OBS] = BIDX['obs/dag']
    d['phase'] = train_s.phase_labels(dict(src=src, stopd=stopd, sdone=d['sdone'], wps=d['wps'], man=man, cmd=cmd, nav=d['nav']), plen)
    # ---- keep weight > 0 only ----
    keep = w > 0
    out = {k: d[k][keep] for k in d}
    out['w'] = w[keep]; out['bucket'] = b[keep]; out['aw_ep'] = aw_ep[keep]
    if new:
        omk = om[keep]; has = omk.sum(1) > 0
        K = scen.MAX_OBJ; ob = p['objs'][np.where(keep)[0][has]][:, :K]; mm = omk[has][:, :K]
        if ob.shape[1] < K:
            ob = np.concatenate([ob, np.zeros((len(ob), K - ob.shape[1], 7), np.float32)], 1)
            mm = np.concatenate([mm, np.zeros((len(mm), K - mm.shape[1]), np.float32)], 1)
        out['objs'] = ob.astype(np.float32); out['obj_m'] = mm.astype(np.float32); out['has_obj'] = has
    else:
        out['objs'] = np.zeros((0, scen.MAX_OBJ, 7), np.float32); out['obj_m'] = np.zeros((0, scen.MAX_OBJ), np.float32)
        out['has_obj'] = np.zeros(int(keep.sum()), bool)
    out['tabs'] = {k: p['tab_' + k] for k in train_g.TABS}
    stats = dict(file=rel, n=n, n_keep=int(keep.sum()), label=lab, has_sdone=has_sd, policy=info.get('policy'), dropped=cnt,
                 by_bucket={BUCKETS[i]: int((out['bucket'] == i).sum()) for i in range(len(BUCKETS)) if (out['bucket'] == i).any()},
                 episodes=int(len(np.unique(ep))), n_train_all=int((ep % 20 != 0).sum()))
    return out, stats


def load_all(files=None, log=print):
    files = files or FILES
    parts, stats = [], []
    t0 = time.time()
    for i, fr in enumerate(files):
        rel, so, om = fr[:3]; dag = (fr[4] if fr[4] == 'ctl' else bool(fr[4])) if len(fr) > 4 else False
        o, st = load_file(rel, so, om, dag=dag); o['file'] = np.full(len(o['w']), i, np.int16); parts.append(o); stats.append(st)
        log(f'loaded {rel}: {st["n"]} -> {st["n_keep"]} (w>0), label {st["label"]}, {time.time() - t0:.0f}s')
    d = {}
    moff, orow = 0, 0
    for o in parts:
        n = len(o['w'])
        o['map'] = o['map'] + moff; moff += len(o['tabs']['lane_pts'])
        row = np.full(n, -1, np.int64); hv = o.pop('has_obj'); row[hv] = orow + np.arange(int(hv.sum())); orow += int(hv.sum()); o['obj_row'] = row
        for k, v in o.items():
            if k == 'tabs':
                for kk, vv in v.items():
                    d.setdefault('tab_' + kk, []).append(vv)
            else:
                d.setdefault(k, []).append(v)
    parts.clear()
    d = {k: np.concatenate(v) for k, v in d.items()}
    d['cmd3'] = np.minimum(d['cmd'], 2); d['own3'] = np.minimum(d['own'], 2)
    return d, stats
