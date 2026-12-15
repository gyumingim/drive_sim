"""Train the scenario-interface student (model.Student(scen=True)) on gen_s.py data.
Tokens = train_g.tokens (lane/car/ped/sig, unchanged) + new ego token (signed v, cmd 4, own 4) + obj tokens (student_s).
--init: a scen checkpoint (full load) or an old-interface checkpoint such as data/student_r4.pt (warm start where shapes match).
python train_s.py --data data/s1_d0.npz --out data/student_s1_iter0.pt --init data/student_r4.pt --minutes 40"""
import argparse, json, sys, time
import numpy as np
import torch
import train_g
import scen
import student_s
import stopage, os
SA = False   # cyc13: compute the offline 'seconds stopped' feature per file (cached in data/sa_cache)
from model import Student

SAMPLE = train_g.SAMPLE + ['objs', 'obj_m', 'src', 'man', 'nav', 'sdone']
LABEL_KEY = 'wps'   # cyc10: '--label_key wps_fix10' -> files that carry that key use it as the label (dual-labelled DAgger files)


def load(files):
    """gen_s files and old gen_g files (r4 data: converted on the fly -> no objects, src=-1 map, man=0, cmd/own 0..2 unchanged).
    Objects are kept compactly: only samples that saw any static object get a row in d['objs'] (d['obj_row'] = -1 otherwise)."""
    d, off, orow = {}, 0, 0
    for f in files.split(','):
        p = np.load(f); n = len(p['wps']); n_maps = p['tab_lane_pts'].shape[0]
        for k in [x for x in SAMPLE if x not in ('objs', 'obj_m', 'src', 'man', 'nav', 'sdone')] + ['wps', 'episode']:
            kk = LABEL_KEY if (k == 'wps' and LABEL_KEY in p.files) else k
            d.setdefault(k, []).append(p[kk] + off if k == 'map' else p[kk])
        new = 'obj_m' in p.files
        om = p['obj_m'] if new else np.zeros((n, 1), np.float32)
        has = om.sum(1) > 0
        row = np.full(n, -1, np.int64); row[has] = orow + np.arange(int(has.sum())); orow += int(has.sum())
        d.setdefault('obj_row', []).append(row)
        if has.any():   # pad / cut to the current MAX_OBJ (s1 files have 24, s2 files 40; nearest-first order in both)
            K = scen.MAX_OBJ; ob = p['objs'][has][:, :K]; mm = om[has][:, :K]
            if ob.shape[1] < K:
                ob = np.concatenate([ob, np.zeros((len(ob), K - ob.shape[1], 7), np.float32)], 1)
                mm = np.concatenate([mm, np.zeros((len(mm), K - mm.shape[1]), np.float32)], 1)
            d.setdefault('objs', []).append(ob); d.setdefault('obj_m', []).append(mm)
        d.setdefault('src', []).append(p['src'] if new else np.full(n, -1, np.int8))
        d.setdefault('man', []).append(p['man'] if new else np.zeros(n, np.int8))
        d.setdefault('sdone', []).append(p['sdone'] if 'sdone' in p.files else np.zeros(n, np.float32))
        d.setdefault('has_sd', []).append(np.full(n, 'sdone' in p.files))
        d.setdefault('nav', []).append(p['nav'] if 'nav' in p.files else np.zeros((n, 7), np.float32))   # s4 files only
        if SA:
            cp = os.path.join('data', 'sa_cache', os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(f)))) + '__' + os.path.basename(f))
            if os.path.exists(cp) and os.path.getmtime(cp) > os.path.getmtime(f):
                q = np.load(cp); ca, ea = q['car'], q['ego']
            else:
                t1 = time.time(); ca, ea = stopage.offline(p['cars'], p['car_m'], p['ego'], p['episode'])
                os.makedirs(os.path.dirname(cp), exist_ok=True); np.savez(cp, car=ca, ego=ea)
                print(f'   stopage offline {f}: {time.time() - t1:.0f}s, stopped-car tokens {int((ca > 0).sum())}, ego>0 {int((ea > 0).sum())}', flush=True)
            if ca.shape[1] < 24:
                ca = np.concatenate([ca, np.zeros((n, 24 - ca.shape[1]), np.float16)], 1)
            d.setdefault('sa_car', []).append(ca[:, :24]); d.setdefault('sa_ego', []).append(ea)
        d.setdefault('file', []).append(np.full(n, len(d.get('file', [])), np.int8))
        d.setdefault('lab_new', []).append(np.full(n, LABEL_KEY != 'wps' and LABEL_KEY in p.files))
        if LABEL_KEY != 'wps':
            print(f'   label key {LABEL_KEY if LABEL_KEY in p.files else "wps"} for {f}', flush=True)
        # episode ids must not collide across files (val split uses episode % 20): seeds already differ per file in run_s1
        for k in train_g.TABS:
            d.setdefault('tab_' + k, []).append(p['tab_' + k])
        off += n_maps
        print(f'loaded {f}: {n} samples, {"gen_s" if new else "old gen_g (converted)"}, with objects {int(has.sum())}', flush=True)
    if 'objs' not in d:
        d['objs'] = [np.zeros((1, scen.MAX_OBJ, 7), np.float32)]; d['obj_m'] = [np.zeros((1, scen.MAX_OBJ), np.float32)]
    d = {k: np.concatenate(v) for k, v in d.items()}
    d['cmd3'] = np.minimum(d['cmd'], 2); d['own3'] = np.minimum(d['own'], 2)   # base tokens use 3 classes; the ego token is rebuilt
    return d


PHASES = ['cruise', 'stop_hold', 'stop_done_go', 'lane_borrow', 'turn_approach', 'turn_reverse', 'turn_forward', 'turn_cusp']


def phase_labels(d, plen):
    """s7 aux target: expert maneuver phase per sample, from expert/world state stored at generation time
    (man = expert turn-around mode, nav gear = expert's current segment direction, cmd = turn-around command, sdone, stopd)
    and the expert label itself (lane-borrow: obs label > 1 m sideways; hold: label < 0.5 m). Files without nav (pre-s4):
    reverse vs forward from the label direction. Order = priority (later rules overwrite earlier ones)."""
    n = len(plen); ph = np.zeros(n, np.int64)
    scn = d['src'] >= 0
    near = (d['stopd'] > -1) & (d['stopd'] < 3)
    ph[scn & near & (plen < 0.5) & (d['sdone'] < 0.5)] = 1
    ph[scn & (d['sdone'] > 0.5)] = 2
    ph[(d['src'] == scen.FAMILIES.index('obs')) & (np.abs(d['wps'][:, :, 1]).max(1) > 1.0)] = 3
    man = d['man'] > 0
    ph[(d['cmd'] == scen.CMD_UTURN) & ~man] = 4
    hasnav = np.abs(d['nav']).sum(1) > 0
    nrm = np.linalg.norm(d['wps'], axis=-1); mv = nrm > 0.2; first = np.where(mv.any(1), mv.argmax(1), 0)
    back_lab = mv.any(1) & (d['wps'][np.arange(n), first, 0] < -0.05)
    rev = np.where(hasnav, d['nav'][:, 1] > 0.5, back_lab)
    ph[man & rev] = 5; ph[man & ~rev] = 6; ph[man & (plen < 0.3)] = 7
    return ph


def tokens_s(d, idx, noise=0.0, drop=0.0, speed_noise=0.0, sig_range=110.0):
    dd = dict(d); dd['cmd'] = d['cmd3']; dd['own'] = d['own3']
    toks, pad = train_g.tokens(dd, idx, noise=noise, drop=drop, sig_range=sig_range)
    ego = torch.from_numpy(d['ego'][idx]).float()
    v = ego[:, 3]
    if speed_noise > 0:   # signed speed: noise but no clamp (negative = reversing); no 'unknown = -1' drop any more
        v = v + speed_noise * torch.randn_like(v) * (v.abs() > 0.05).float()
    sa_ego = None; zero = bool(student_s.CFG.get('stopage_zero'))
    if student_s.CFG.get('stopage'):
        sa_ego = torch.zeros(len(idx)) if zero else torch.from_numpy(d['sa_ego'][idx].astype(np.float32))
    toks['ego'] = student_s.ego_tok(v, torch.from_numpy(d['cmd'][idx].astype(np.int64)), torch.from_numpy(d['stopd'][idx]).float(),
                                    torch.from_numpy(d['own'][idx].astype(np.int64)),
                                    torch.from_numpy(d['nav'][idx]).float() if student_s.CFG.get('nav') else None,
                                    torch.from_numpy(d['sdone'][idx]).float() if student_s.CFG.get('sdone') else None,
                                    bool(student_s.CFG.get('cusp')), sa_ego).unsqueeze(1)
    if student_s.CFG.get('stopage'):
        ca = torch.zeros(len(idx), toks['car'].shape[1], 1) if zero else torch.from_numpy(d['sa_car'][idx][:, :toks['car'].shape[1]].astype(np.float32)).unsqueeze(-1)
        toks['car'] = torch.cat([toks['car'], ca], -1)
    row = d['obj_row'][idx]; hv = row >= 0
    objs = torch.zeros(len(idx), scen.MAX_OBJ, 7); om = torch.zeros(len(idx), scen.MAX_OBJ)
    if hv.any():
        objs[torch.from_numpy(hv)] = torch.from_numpy(d['objs'][row[hv]]).float(); om[torch.from_numpy(hv)] = torch.from_numpy(d['obj_m'][row[hv]]).float()
    if noise > 0:
        objs[..., :2] += noise * torch.randn_like(objs[..., :2])
    if drop > 0:
        om = om * (torch.rand_like(om) > drop).float()
    toks['obj'], pad['obj'] = student_s.obj_tok(ego, objs, om)
    return toks, pad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--minutes', type=float, default=40)
    ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=7e-4)
    ap.add_argument('--speed_noise', type=float, default=0.3)
    ap.add_argument('--upweight', type=float, default=5.0, help='start-moving samples')
    ap.add_argument('--man_weight', type=float, default=3.0, help='turn-around samples (man mode or cmd = turn-around)')
    ap.add_argument('--borrow_weight', type=float, default=1.0, help='lane-borrow samples (obstacle family, label moves > 1 m sideways)')
    ap.add_argument('--drop_old_src', default='', help='family whose samples in the first --old_files files get weight 0 (stale lane table)')
    ap.add_argument('--old_files', type=int, default=0)
    ap.add_argument('--dry', type=int, default=0, help='print the expected loss shares and exit')
    ap.add_argument('--drop_ambig', type=int, default=0, help='s6: weight 0 for stop-zone samples of files without sdone')
    ap.add_argument('--man_cap', type=int, default=0, help='max weighted man samples per episode (0 = no cap)')
    ap.add_argument('--stop_weight', type=float, default=1.0, help='uns stop-hold samples (-1<stopd<3, |v|<0.8, plan < 0.5 m)')
    ap.add_argument('--w_cap', type=float, default=0.0, help='cap of the per-sample weight product (0 = none)')
    ap.add_argument('--max_clo_share', type=float, default=0.0); ap.add_argument('--min_uns_share', type=float, default=0.0)
    ap.add_argument('--drop_old_man', type=int, default=0, help='man-mode samples in the first N files get weight 0')
    ap.add_argument('--recent', type=int, default=0, help='the last N --data files count as new data')
    ap.add_argument('--recent_frac', type=float, default=0.0, help='share of every batch drawn from the new files')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0, help='s7: training seed (init of new params, batch order)')
    ap.add_argument('--aux_weight', type=float, default=0.0, help='s7: weight of the maneuver-phase CE loss (0 = off)')
    ap.add_argument('--w_total_cap', type=float, default=0.0, help='s7: cap of the FULL per-sample weight product')
    ap.add_argument('--max_share', type=float, default=0.0, help='s7: abort if any family exceeds this expected loss share (%%)')
    ap.add_argument('--cusp_feat', type=int, default=0, help='cyc10: add the signed distance-to-cusp ego feature (student_s.cusp_feat, zero-init column)')
    ap.add_argument('--zero_old_stop', type=int, default=0, help='cyc11: weight 0 for old-label stop-zone samples (files without --label_key)')
    ap.add_argument('--label_key', default='wps', help='cyc10: label array name in dual-labelled files (wps_fix10 = cusp-approach expert)')
    ap.add_argument('--zero_old_cusp', type=float, default=0.0, help='cyc10: weight 0 for reverse man samples with 0 < along <= X m whose label is the OLD expert (files without --label_key)')
    ap.add_argument('--stopage', type=int, default=0, help="cyc13: + 'seconds stopped' car/ego columns (zero-init)")
    ap.add_argument('--stopage_zero', type=int, default=0, help='cyc13: same architecture, feature fed as 0 (control arm)')
    ap.add_argument('--src_mult', default='', help="cyc13: per-family weight multipliers before the total cap, e.g. 'uns=0.8,clo=1.2'")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    LABEL_KEY = a.label_key
    if a.cusp_feat:
        student_s.CFG['cusp'] = True
    if a.stopage:
        student_s.CFG['stopage'] = True; student_s.CFG['stopage_zero'] = bool(a.stopage_zero); SA = not a.stopage_zero
    t0 = time.time()
    d = load(a.data)
    val = (d['episode'] % 20) == 0
    tr_idx, va_idx = np.where(~val)[0], np.where(val)[0]
    va_idx = va_idx[np.random.permutation(len(va_idx))[:20000]]
    print(f'samples train {len(tr_idx)} val {len(va_idx)} maps {len(d["tab_lane_pts"])} prep {time.time() - t0:.0f}s', flush=True)
    cfg = dict(student_s.CFG)
    net = Student(**cfg)
    init_info = None
    if a.init:
        c = torch.load(a.init, map_location='cpu')
        if c['cfg'].get('scen') and c['state']['emb.ego.0.weight'].shape == net.state_dict()['emb.ego.0.weight'].shape:
            net.load_state_dict(c['state']); init_info = dict(full=a.init)
        else:
            init_info = student_s.warm_start(net, a.init)
        print('init', json.dumps(init_info), flush=True)
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(d['wps']), 1, 2), np.float32), d['wps']], 1), axis=1), axis=-1).sum(-1)
    sm = (np.abs(d['ego'][:, 3]) < 0.5) & (plen > 3.0)
    turn = (d['man'] > 0) | (d['cmd'] == scen.CMD_UTURN)
    borrow = (d['src'] == scen.FAMILIES.index('obs')) & (np.abs(d['wps'][:, :, 1]).max(1) > 1.0)
    # s6: the cap applies to start x turn-around only (obs lane-borrow x6 keeps its full effect); hold is multiplied below
    sw = np.where(sm, a.upweight, 1.0) * np.where(turn, a.man_weight, 1.0)
    if a.w_cap:
        print(f'start x man cap {a.w_cap}: {int((sw > a.w_cap).sum())} samples capped', flush=True); sw = np.minimum(sw, a.w_cap)
    d['w'] = (sw * np.where(borrow, a.borrow_weight, 1.0)).astype(np.float32)
    if a.drop_ambig:   # old files without the stop-done bit: stop-zone samples are ambiguous (stay vs go) -> weight 0
        amb = (~d['has_sd']) & np.isin(d['src'], [scen.FAMILIES.index('uns'), scen.FAMILIES.index('clo')]) & (d['stopd'] > -1) & (d['stopd'] < 3) & (np.abs(d['ego'][:, 3]) < 0.8) & (d['cmd'] != scen.CMD_UTURN)
        d['w'][amb] = 0.0; print(f'weight 0 for {int(amb.sum())} ambiguous stop-zone samples of files without sdone', flush=True)
    if a.drop_old_man:   # s4: turn-around labels of older files (old planner: no recovery inside the margin, dwell, folded cusps)
        dead = (d['man'] > 0) & (d['file'] < a.drop_old_man); d['w'][dead] = 0.0
        print(f'weight 0 for {int(dead.sum())} old man-mode samples (files < {a.drop_old_man})', flush=True)
    if a.drop_old_src:
        dead = (d['src'] == scen.FAMILIES.index(a.drop_old_src)) & (d['file'] < a.old_files)
        d['w'][dead] = 0.0
        print(f'weight 0 for {int(dead.sum())} old {a.drop_old_src} samples (files < {a.old_files})', flush=True)
    if a.man_cap:   # s5: at most man_cap turn-around samples per episode keep their weight (stuck episodes cannot flood the loss)
        mi = np.where((d['man'] > 0) & (d['w'] > 0))[0]
        if len(mi):
            key = d['file'][mi].astype(np.int64) * 10**9 + d['episode'][mi].astype(np.int64)
            o = np.lexsort((np.random.default_rng(7).random(len(mi)), key)); ks = key[o]
            first = np.r_[0, np.where(np.diff(ks) != 0)[0] + 1]; rank = np.arange(len(ks)) - np.repeat(first, np.diff(np.r_[first, len(ks)]))
            dead = mi[o[rank >= a.man_cap]]; d['w'][dead] = 0.0
            print(f'man cap {a.man_cap}/episode: weight 0 for {len(dead)} of {len(mi)} weighted man samples', flush=True)
    if a.stop_weight != 1.0:   # s5: uns stop-hold labels (near the line, slow, label says stay)
        hold = (d['src'] == scen.FAMILIES.index('uns')) & (d['stopd'] > -1) & (d['stopd'] < 3) & (np.abs(d['ego'][:, 3]) < 0.8) & (plen < 0.5) & (d['sdone'] < 0.5)
        d['w'][hold] *= a.stop_weight
        print(f'uns stop-hold samples {int(hold.sum())} (x{a.stop_weight})', flush=True)
    for kv in [x for x in a.src_mult.split(',') if x]:
        fam, mul = kv.split('='); sel = d['src'] == (-1 if fam == 'map' else scen.FAMILIES.index(fam))
        d['w'][sel] *= float(mul); print(f'src_mult {fam} x{mul}: {int(sel.sum())} samples', flush=True)
    if a.w_total_cap:
        print(f'total weight cap {a.w_total_cap}: {int((d["w"] > a.w_total_cap).sum())} samples capped', flush=True); d['w'] = np.minimum(d['w'], a.w_total_cap).astype(np.float32)
    if a.zero_old_cusp:   # cyc10: old-expert labels in the cusp approach contradict the new (fix10) labels -> weight 0
        al = student_s.cusp_feat(torch.from_numpy(d['nav'])).numpy()
        dead = (d['man'] > 0) & (d['nav'][:, 1] > 0.5) & (al > 0) & (al <= a.zero_old_cusp) & ~d['lab_new']
        print(f'zero_old_cusp {a.zero_old_cusp}: weight 0 for {int((dead & (d["w"] > 0)).sum())} old-label reverse cusp-approach samples', flush=True); d['w'][dead] = 0.0
    if a.zero_old_stop:   # cyc11: old-expert stop-sign labels (creep to line-0.3) contradict the fix11 labels (stop at line-0.8, hold) -> weight 0
        dead = np.isin(d['src'], [scen.FAMILIES.index('uns'), scen.FAMILIES.index('clo')]) & (d['man'] == 0) & (d['cmd'] != scen.CMD_UTURN) &                (d['sdone'] < 0.5) & (d['stopd'] > -1.5) & (d['stopd'] < 3.0) & ~d['lab_new']
        print(f'zero_old_stop: weight 0 for {int((dead & (d["w"] > 0)).sum())} old-label stop-zone samples (-1.5<stopd<3, sdone 0)', flush=True); d['w'][dead] = 0.0
    al = student_s.cusp_feat(torch.from_numpy(d['nav'])).numpy(); rv = (d['man'] > 0) & (d['nav'][:, 1] > 0.5)
    print('near-cusp reverse samples (weight>0): before 0-1 m', int((rv & (al > 0) & (al <= 1) & (d['w'] > 0)).sum()), 'past cusp', int((rv & (al <= 0) & (d['w'] > 0)).sum()),
          'new-label', int((rv & (al <= 1.5) & d['lab_new'] & (d['w'] > 0)).sum()), flush=True)
    d['phase'] = phase_labels(d, plen)
    print('phase counts (weight>0)', json.dumps({PHASES[k]: int(((d['phase'] == k) & (d['w'] > 0)).sum()) for k in range(len(PHASES))}), flush=True)
    print(f'lane-borrow samples {int(borrow.sum())} (x{a.borrow_weight}, {100 * borrow.mean():.2f}%), turn-around incl. approach {int(turn.sum())} (x{a.man_weight}, {100 * turn.mean():.2f}%)', flush=True)
    print(f'start-moving samples {int(sm.sum())} (x{a.upweight}), turn-around samples {int((d["man"] > 0).sum())} (x{a.man_weight}), '
          f'by src { {int(k): int((d["src"] == k).sum()) for k in np.unique(d["src"])} }', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(tr_idx) // a.bs); total = steps_per_ep * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    log = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), init=init_info, n_train=int(len(tr_idx)), n_val=int(len(va_idx)), epochs=[])
    log_path = a.out.replace('.pt', '_log.json')
    t_train = time.time(); stop = False; gstep = 0
    nfile = int(d['file'].max()) + 1
    new_tr = tr_idx[d['file'][tr_idx] >= nfile - a.recent] if a.recent else tr_idx[:0]
    nb_new = int(round(a.bs * a.recent_frac)) if len(new_tr) else 0
    if nb_new:
        print(f'new-data share {a.recent_frac}: {len(new_tr)} new train samples, ~{total * nb_new / len(new_tr):.2f} passes over them', flush=True)
    log['new_passes'] = round(total * nb_new / len(new_tr), 2) if nb_new else None
    # expected loss share per family under the batch mix (uniform over train + recent_frac from the newest files), before training
    pr = np.full(len(tr_idx), (1 - (nb_new / a.bs)) / len(tr_idx))
    if nb_new:
        isnew = d['file'][tr_idx] >= nfile - a.recent; pr[isnew] += (nb_new / a.bs) / len(new_tr)
    wl = pr * d['w'][tr_idx]; W = wl.sum(); sr = d['src'][tr_idx]
    share = {('map' if k < 0 else scen.FAMILIES[k]): round(100 * float(wl[sr == k].sum() / W), 1) for k in range(-1, len(scen.FAMILIES))}
    share['turn-around (man)'] = round(100 * float(wl[d['man'][tr_idx] > 0].sum() / W), 1)
    print('expected loss share %', json.dumps(share), flush=True); log['loss_share'] = share
    if a.max_clo_share and share['clo'] > a.max_clo_share or a.min_uns_share and share['uns'] < a.min_uns_share:
        print(f'ABORT: clo {share["clo"]}% (max {a.max_clo_share}) / uns {share["uns"]}% (min {a.min_uns_share})', flush=True); sys.exit(3)
    if a.max_share and max(v for k, v in share.items() if k != 'turn-around (man)') > a.max_share:
        print(f'ABORT: a family exceeds {a.max_share}% of the expected loss', flush=True); sys.exit(3)
    wl_ph = {PHASES[k]: round(100 * float(wl[d['phase'][tr_idx] == k].sum() / W), 1) for k in range(len(PHASES))}
    print('expected loss share by phase %', json.dumps(wl_ph), flush=True); log['loss_share_phase'] = wl_ph
    # cyc14: sampling share (draw probability of weight>0 samples) and loss share of the stop-line subsets + per file
    pw = pr * (d['w'][tr_idx] > 0); PW = pw.sum(); T_ = tr_idx
    base = np.isin(d['src'][T_], [scen.FAMILIES.index('uns'), scen.FAMILIES.index('clo')]) & (d['man'][T_] == 0) & (d['cmd'][T_] != scen.CMD_UTURN) & (d['sdone'][T_] < 0.5)
    sd_, pl_, vv_ = d['stopd'][T_], plen[T_], np.abs(d['ego'][T_, 3]); isclo = d['src'][T_] == scen.FAMILIES.index('clo')
    sub = {'overshoot_corr_clo': base & isclo & (sd_ > -1.5) & (sd_ < 0.6) & (pl_ < 0.5),
           'overshoot_corr_uns+clo': base & (sd_ > -1.5) & (sd_ < 0.6) & (pl_ < 0.5),
           'creep_label_uns+clo': base & (sd_ > -1.5) & (sd_ < 3) & (vv_ < 1.0) & (pl_ >= 0.5) & (pl_ < 1.5),
           'hold_label_uns+clo': base & (sd_ > -1.5) & (sd_ < 3) & (vv_ < 1.0) & (pl_ < 0.5),
           'stop_done_go': d['phase'][T_] == 2}
    ex = {k: dict(n=int((m & (d['w'][T_] > 0)).sum()), draw=round(100 * float(pw[m].sum() / PW), 4), loss=round(100 * float(wl[m].sum() / W), 4)) for k, m in sub.items()}
    fl = d['file'][T_]; names = a.data.split(',')
    ex['by_file'] = {os.path.basename(names[i]): dict(draw=round(100 * float(pw[fl == i].sum() / PW), 3), loss=round(100 * float(wl[fl == i].sum() / W), 3)) for i in range(nfile)}
    print('stop-line subset shares % (draw = sampling share of weight>0 samples, loss = expected loss share)', json.dumps(ex), flush=True); log['subset_share'] = ex
    if a.dry:
        print('dry run: shares only', flush=True); sys.exit(0)
    rng = np.random.default_rng(1 + a.seed)
    for e in range(a.epochs):
        net.train(); perm = np.random.permutation(tr_idx); tl = []
        for k in range(steps_per_ep):
            if gstep >= total:
                stop = True; break
            ii = perm[k * a.bs:(k + 1) * a.bs]
            if nb_new:
                ii = np.concatenate([ii[:a.bs - nb_new], new_tr[rng.integers(len(new_tr), size=nb_new)]])
            ii = np.sort(ii)
            toks, pad = tokens_s(d, ii, noise=0.2, drop=0.05, speed_noise=a.speed_noise)
            y = torch.from_numpy(d['wps'][ii]); wt = torch.from_numpy(d['w'][ii])
            if a.aux_weight:
                pred, logit = net(toks, pad, with_aux=True)
                ce = torch.nn.functional.cross_entropy(logit, torch.from_numpy(d['phase'][ii]), reduction='none')
                loss = ((pred - y).abs().mean(dim=(1, 2)) * wt).sum() / wt.sum() + a.aux_weight * (ce * wt).sum() / wt.sum()
            else:
                loss = ((net(toks, pad) - y).abs().mean(dim=(1, 2)) * wt).sum() / wt.sum()
            gstep += 1
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tl.append(loss.item())
            if (time.time() - t_train) / 60 > a.minutes:
                stop = True; break
        net.eval(); errs = []; pacc = []
        with torch.no_grad():
            for k in range(0, len(va_idx), 2048):
                ii = va_idx[k:k + 2048]; toks, pad = tokens_s(d, ii); y = torch.from_numpy(d['wps'][ii])
                pred, logit = net(toks, pad, with_aux=True)
                errs.append((pred - y).norm(dim=-1).numpy())
                if logit is not None:
                    pacc.append((logit.argmax(1).numpy() == d['phase'][ii]))
        err = np.concatenate(errs) if errs else np.zeros((0, 8)); vs = d['src'][va_idx]
        by = {('map' if s < 0 else scen.FAMILIES[s]): round(float(err[vs == s].mean()), 3) for s in np.unique(vs)}
        man = d['man'][va_idx] > 0
        row = dict(epoch=e + 1, train_l1=float(np.mean(tl)) if tl else None, val_ade=float(err.mean()) if len(err) else None,
                   val_fde=float(err[:, -1].mean()) if len(err) else None, val_ade_by_src=by,
                   val_ade_man=round(float(err[man].mean()), 3) if man.any() else None,
                   val_phase_acc=round(float(np.concatenate(pacc).mean()), 4) if pacc else None,
                   val_phase_acc_by={PHASES[k]: round(float(np.concatenate(pacc)[d['phase'][va_idx] == k].mean()), 3) for k in range(len(PHASES)) if pacc and (d['phase'][va_idx] == k).any()}, minutes=round((time.time() - t_train) / 60, 2), steps=len(tl))
        log['epochs'].append(row); print(json.dumps(row), flush=True)
        torch.save(dict(state=net.state_dict(), cfg=cfg, args=vars(a), epoch=e + 1, init=init_info, max_obj=scen.MAX_OBJ), a.out)
        json.dump(log, open(log_path, 'w'), indent=1)
        if stop:
            print('time budget reached', flush=True); break
    log['train_minutes'] = round((time.time() - t_train) / 60, 2)
    json.dump(log, open(log_path, 'w'), indent=1)
    print('done', log['train_minutes'], 'min')
