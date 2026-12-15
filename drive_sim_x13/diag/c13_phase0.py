"""cyc13 Phase 0: open-loop hold/go accuracy of a student at uns decision frames, by category, per data file.
python diag/c13_phase0.py OUT.json CKPT NAME=FILE[:split] ...      split: all | train (episode % 20 != 0) | val
Categories from the map tags (scen.build_uns(seed, held=False) rebuilt from the episode seed; files must be standard uns, no UNS_WIDE12/ALLWAY13):
  allway (4방향 일시정지), minor (일시정지(부도로)), uleft (비보호 좌회전), prio (우선도로) + 'lead' = stopped car ahead frames (any tag).
Decision frames: src uns, man 0, cmd != 3, -6 < stopd < 4, |v| < 3; allway/minor also sdone = 1.
Expert (wps_fix11 if present): hold < 0.5 m, go > 1.5 m (creep dropped). Student go if plan >= 1.0 m. Balanced accuracy = mean(hold acc, go acc).
Lead: perceived car with v < 0.25 at ego-frame 2 < x < 30, |y| < 1.6 (any uns frame, man 0); same hold/go metric + stop-short accuracy
(student plan < gap - 0.5 m given expert plan < gap - 1.0 m, gap = x - CAR_L). 95 % CI by episode bootstrap (300)."""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import scen, train_s, student_s
from model import load_student
torch.set_num_threads(int(os.environ.get('THREADS', '4')))
CAT = {'4방향 일시정지': 'allway', '일시정지(부도로)': 'minor', '비보호 좌회전': 'uleft', '우선도로': 'prio'}


def plen(w):
    return np.linalg.norm(np.diff(np.concatenate([np.zeros((len(w), 1, 2), np.float32), w], 1), axis=1), axis=-1).sum(-1)


def bal(lab_go, stu_go, ep, rng, nb=300):
    def f(m):
        h = m & ~lab_go; g = m & lab_go
        ha = (~stu_go[h]).mean() if h.any() else np.nan; ga = stu_go[g].mean() if g.any() else np.nan
        return ha, ga, np.nanmean([ha, ga])
    allm = np.ones(len(ep), bool); ha, ga, ba = f(allm)
    ue = np.unique(ep); bs = []
    idx = {e: np.where(ep == e)[0] for e in ue}
    for _ in range(nb):
        pick = rng.choice(ue, len(ue)); ii = np.concatenate([idx[e] for e in pick])
        lg, sg = lab_go[ii], stu_go[ii]
        h = ~lg; hh = (~sg[h]).mean() if h.any() else np.nan; gg = sg[lg].mean() if lg.any() else np.nan
        bs.append(np.nanmean([hh, gg]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(n=int(len(ep)), episodes=int(len(ue)), n_hold=int((~lab_go).sum()), n_go=int(lab_go.sum()),
                hold_acc=round(float(ha) * 100, 1) if ha == ha else None, go_acc=round(float(ga) * 100, 1) if ga == ga else None,
                bal_acc=round(float(ba) * 100, 1), ci95=[round(float(lo) * 100, 1), round(float(hi) * 100, 1)])


def main():
    out_p, ck = sys.argv[1], sys.argv[2]
    net = load_student(ck); train_s.LABEL_KEY = 'wps_fix11'
    for k in ('stopage', 'stopage_zero'):
        student_s.CFG[k] = bool(getattr(net, k, False))
    train_s.SA = bool(student_s.CFG.get('stopage')) and not student_s.CFG.get('stopage_zero')
    rng = np.random.default_rng(0); res = {}
    tag_cache = {}
    for spec in sys.argv[3:]:
        name, f = spec.split('=', 1); split = 'all'
        if f.endswith((':train', ':val', ':all')):
            f, split = f.rsplit(':', 1)
        d = train_s.load(f)
        if student_s.CFG.get('stopage') and not student_s.CFG.get('stopage_zero') and 'sa_car' not in d:
            raise SystemExit('stopage model needs SA=True load')
        n = len(d['wps']); src = d['src']; ep = d['episode']
        keep = (src == scen.FAMILIES.index('uns')) & (d['man'] == 0) & (d['cmd'] != scen.CMD_UTURN)
        if split == 'train':
            keep &= (ep % 20) != 0
        elif split == 'val':
            keep &= (ep % 20) == 0
        v = np.abs(d['ego'][:, 3]); stopd = d['stopd']; sd = d['sdone'] > 0.5
        win = keep & (stopd > -6) & (stopd < 4) & (v < 3)
        # categories by episode
        cat = np.full(n, '', object)
        for e in np.unique(ep[keep]):
            if e not in tag_cache:
                tag_cache[e] = CAT.get(scen.build_uns(int(e), held=False).tags[1], 'other')
            cat[ep == e] = tag_cache[e]
        # stopped lead car (ego frame)
        ego = d['ego']; c, s = np.cos(ego[:, 2]), np.sin(ego[:, 2])
        dx = d['cars'][..., 0] - ego[:, 0:1]; dy = d['cars'][..., 1] - ego[:, 1:2]
        px = c[:, None] * dx + s[:, None] * dy; py = -s[:, None] * dx + c[:, None] * dy
        lead_m = (d['car_m'] > 0) & (np.abs(d['cars'][..., 3]) < 0.25) & (px > 2) & (px < 30) & (np.abs(py) < 1.6)
        gap = np.where(lead_m, px - scen.CAR_L, np.inf).min(1)
        lead = keep & lead_m.any(1)
        lab = plen(d['wps'])
        sel = np.where(win | lead)[0]
        pred = np.zeros(n, np.float32)
        with torch.no_grad():
            for k in range(0, len(sel), 2048):
                ii = sel[k:k + 2048]; toks, pad = train_s.tokens_s(d, ii)
                pred[ii] = plen(net(toks, pad).numpy())
        lab_ok = (lab < 0.5) | (lab > 1.5); lab_go = lab > 1.5; stu_go = pred >= 1.0
        row = {}
        for cname in ('allway', 'minor', 'uleft', 'prio'):
            m = win & lab_ok & (cat == cname)
            if cname in ('allway', 'minor'):
                m &= sd
            if m.sum() >= 5:
                row[cname] = bal(lab_go[m], stu_go[m], ep[m], rng)
        m = lead & lab_ok
        if m.sum() >= 5:
            row['lead'] = bal(lab_go[m], stu_go[m], ep[m], rng)
            ms = lead & (lab < gap - 1.0)
            row['lead']['stop_short_n'] = int(ms.sum()); row['lead']['stop_short_acc'] = round(float((pred[ms] < gap[ms] - 0.5).mean()) * 100, 1) if ms.any() else None
        row['_frames'] = dict(uns_samples=int(keep.sum()), episodes_by_cat={k: int(len(np.unique(ep[keep & (cat == k)]))) for k in ('allway', 'minor', 'uleft', 'prio', 'other')})
        res[name] = dict(file=f, split=split, **row)
        print(name, json.dumps(row, ensure_ascii=False), flush=True)
        del d
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ckpt=ck, inputs=sys.argv[3:], label='wps_fix11 (else wps)',
                   rule='hold<0.5m go>1.5m, student go>=1.0m, balanced acc; allway/minor need sdone=1', res=res),
              open(out_p, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
