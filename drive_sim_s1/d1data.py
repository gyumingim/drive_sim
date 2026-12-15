"""d1 loader for the REGENERATED corpus (d1gen.py files, fixed-expert labels 'wps'). Same sample weights as the r1/r2 recipe
(r1data.load_file: still-start x5, turn-around/man x6, obstacle borrow x6, cap 8 then 6, man cap 150/episode), same scene-tag buckets,
all-way-stop tag from the stored per-sample 'aw' bit (works for 'uny' maps too). New per-file tags -> buckets:
  dag  : student-driven file -> its obstacle samples go to obs/dag (r2 rule)
  mine : all intersection samples -> uns/mine (src uns) / rot/mine (src rot)
  cf   : counterfactual pairs -> uns/cf (src uns) / rot/cf
  pers : NPC-personality file -> uns/pers / rot/pers (other families keep their normal bucket)
Manifest = json list of {file, tag}. Future-position labels (fut, fut_m) are kept for the prediction head."""
import json, os, time
import numpy as np
import scen, train_s, r1data

S = r1data.S
FAMS = r1data.FAMS
UNS, CLO, OBS, ROT = scen.FAMILIES.index('uns'), scen.FAMILIES.index('clo'), scen.FAMILIES.index('obs'), scen.FAMILIES.index('rot')
BUCKETS = r1data.BUCKETS + ['uns/mine', 'rot/mine', 'uns/cf', 'rot/cf', 'uns/pers', 'rot/pers', 'obs/dis', 'uns/dis']
BIDX = {b: i for i, b in enumerate(BUCKETS)}
SAMPLE = r1data.train_g.SAMPLE


def load_file(rel, tag='', rng_seed=7):
    f = rel if os.path.isabs(rel) else os.path.join(S, rel); p = np.load(f); n = len(p['wps'])
    info = json.load(open(f[:-4] + '_info.json', encoding='utf-8')) if os.path.exists(f[:-4] + '_info.json') else {}
    d = {k: p[k] for k in SAMPLE + ['episode']}
    d['wps'] = p['wps']; d['src'] = p['src']; d['man'] = p['man']; d['sdone'] = p['sdone']; d['nav'] = p['nav']
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((n, 1, 2), np.float32), d['wps']], 1), axis=1), axis=-1).sum(-1)
    v = d['ego'][:, 3]; src = d['src']; stopd = d['stopd']; cmd = d['cmd']; man = d['man']
    sm = (np.abs(v) < 0.5) & (plen > 3.0)
    turn = (man > 0) | (cmd == scen.CMD_UTURN)
    borrow = (src == OBS) & (np.abs(d['wps'][:, :, 1]).max(1) > 1.0)
    w = (np.minimum(np.where(sm, 5.0, 1.0) * np.where(turn, 6.0, 1.0), 8.0) * np.where(borrow, 6.0, 1.0)).astype(np.float32)
    cnt = {}
    mi = np.where((man > 0) & (w > 0))[0]
    if len(mi):
        key = d['episode'][mi].astype(np.int64) * 64 + p['variant'][mi].astype(np.int64)
        o = np.lexsort((np.random.default_rng(rng_seed).random(len(mi)), key)); ks = key[o]
        first = np.r_[0, np.where(np.diff(ks) != 0)[0] + 1]; rank = np.arange(len(ks)) - np.repeat(first, np.diff(np.r_[first, len(ks)]))
        dead = mi[o[rank >= 150]]; cnt['man_cap'] = len(dead); w[dead] = 0
    w = np.minimum(w, 6.0)
    uc = np.isin(src, [UNS, CLO]); fam = np.where(src < 0, 0, src.astype(np.int64) + 1)
    base = uc & (man == 0) & (cmd != scen.CMD_UTURN) & (d['sdone'] < 0.5)
    ovs = base & (stopd > -1.5) & (stopd < 0.6) & (plen < 0.5)
    ep = d['episode'] * 64 + p['variant'].astype(np.int64); brk = np.r_[True, ep[1:] != ep[:-1]]
    cs = np.cumsum(turn.astype(np.int64)); start = np.maximum.accumulate(np.where(brk, np.arange(n), 0))
    seen_turn = ((cs - turn.astype(np.int64)) - (cs[start] - turn[start].astype(np.int64))) > 0
    postturn = (src == CLO) & (man == 0) & (cmd != scen.CMD_UTURN) & seen_turn & (stopd > -1.5) & (stopd < 20) & (d['sdone'] < 0.5)
    zone = (src == UNS) & (man == 0) & (stopd > -1.5) & (stopd < 3.0) & (np.abs(v) < 1.5)
    aw_ep = (src == UNS) & (p['aw'] > 0)
    b = np.array([BIDX[f + '/other'] for f in FAMS], np.int8)[fam]
    b[zone & ~aw_ep] = BIDX['uns/launch']; b[zone & aw_ep] = BIDX['uns/aw']
    b[postturn] = BIDX['clo/postturn']
    b[ovs & (src == UNS)] = BIDX['uns/ovs']; b[ovs & (src == CLO)] = BIDX['clo/ovs']
    b[turn & (src == CLO)] = BIDX['clo/turn']
    if tag == 'dag':
        b[src == OBS] = BIDX['obs/dag']
    elif tag in ('mine', 'cf', 'pers'):
        b[src == UNS] = BIDX['uns/' + tag]; b[src == ROT] = BIDX['rot/' + tag]
    elif tag == 'dis':
        b[src == UNS] = BIDX['uns/dis']; b[src == OBS] = BIDX['obs/dis']
    d['phase'] = train_s.phase_labels(dict(src=src, stopd=stopd, sdone=d['sdone'], wps=d['wps'], man=man, cmd=cmd, nav=d['nav']), plen)
    keep = w > 0
    out = {k: d[k][keep] for k in d}
    out['w'] = w[keep]; out['bucket'] = b[keep]; out['aw_ep'] = aw_ep[keep]
    out['fut'] = p['fut'][keep].astype(np.float32); out['fut_m'] = p['fut_m'][keep]
    out['cext'] = p['cext'][keep].astype(np.float32); out['eext'] = p['eext'][keep].astype(np.float32)
    om = p['obj_m'][keep]; has = om.sum(1) > 0
    out['objs'] = p['objs'][np.where(keep)[0][has]].astype(np.float32); out['obj_m'] = om[has].astype(np.float32); out['has_obj'] = has
    out['tabs'] = {k: p['tab_' + k] for k in r1data.train_g.TABS}
    stats = dict(file=rel, tag=tag, n=n, n_keep=int(keep.sum()), policy=info.get('policy'), dropped=cnt, created=info.get('created'),
                 by_bucket={BUCKETS[i]: int((out['bucket'] == i).sum()) for i in range(len(BUCKETS)) if (out['bucket'] == i).any()},
                 episodes=int(len(np.unique(ep))))
    return out, stats


def load_all(manifest, log=print):
    parts, stats = [], []; t0 = time.time()
    for i, it in enumerate(manifest):
        o, st = load_file(it['file'], it.get('tag', '')); o['file'] = np.full(len(o['w']), i, np.int16); parts.append(o); stats.append(st)
        log(f'loaded {it["file"]} [{it.get("tag", "")}]: {st["n"]} -> {st["n_keep"]}, {time.time() - t0:.0f}s')
    d = {}; moff, orow = 0, 0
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
    return d, stats
