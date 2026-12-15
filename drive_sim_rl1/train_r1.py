"""r1: train the scen student FROM SCRATCH (random init, same architecture as s12 = student_s.CFG) on all included data with a fixed
(family, scene-tag) bucket share sampler (independent of file order; no --recent). Loss = s12 recipe (L1 x per-sample weight + 0.2 x phase CE).
python train_r1.py --shares logs/shares_r1.json --out data/r1_s0.pt --seed 0 --steps 8000 --threads 6 [--dry 1] [--files 0,5,40]"""
import argparse, json, os, sys, time, threading, queue
import numpy as np
import torch
import scen, student_s, train_s, r1data
from model import Student

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shares', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=8000)
    ap.add_argument('--lr', type=float, default=7e-4); ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--threads', type=int, default=6); ap.add_argument('--minutes', type=float, default=600)
    ap.add_argument('--val_every', type=int, default=500); ap.add_argument('--val_n', type=int, default=20000)
    ap.add_argument('--snap_every', type=int, default=2000)
    ap.add_argument('--aux_weight', type=float, default=0.2); ap.add_argument('--speed_noise', type=float, default=0.3)
    ap.add_argument('--max_share', type=float, default=35.0); ap.add_argument('--max_w', type=float, default=6.0)
    ap.add_argument('--dry', type=int, default=0); ap.add_argument('--files', default='', help='smoke only: subset of r1data.FILES indices')
    ap.add_argument('--prefetch', type=int, default=0)
    ap.add_argument('--ref', default='', help='checkpoint evaluated once on the same val set (e.g. data/student_s12.pt)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    t0 = time.time()
    SH = json.load(open(a.shares, encoding='utf-8'))
    target = SH['bucket_draw']   # bucket -> draw share (sums to 1)
    files = r1data.FILES if not a.files else [r1data.FILES[int(i)] for i in a.files.split(',')]
    d, fstats = r1data.load_all(files, log=lambda m: print(m, flush=True))
    val = (d['episode'] % 20) == 0
    print(f'loaded {len(d["w"])} samples (w>0), val {int(val.sum())}, prep {time.time() - t0:.0f}s', flush=True)
    LM = SH.get('loss_mult', {})   # fixed family loss multipliers (= s12 src_mult), applied before the x6 cap
    fam_i = np.where(d['src'] < 0, 0, d['src'].astype(np.int64) + 1)
    mult = np.array([LM.get(f, 1.0) for f in r1data.FAMS], np.float32)[fam_i]
    d['w'] = np.minimum(d['w'] * mult, a.max_w).astype(np.float32); del fam_i, mult
    print('loss_mult', json.dumps(LM), 'max weight', float(d['w'].max()), flush=True)
    assert float(d['w'].max()) <= a.max_w + 1e-6, 'weight product above cap'
    B = r1data.BUCKETS
    tr_b = {b: np.where(~val & (d['bucket'] == i))[0] for i, b in enumerate(B)}
    va_b = {b: np.where(val & (d['bucket'] == i))[0] for i, b in enumerate(B)}
    p = np.array([target.get(b, 0.0) for b in B], np.float64)
    if a.files:   # smoke subset: drop empty buckets and renormalise
        p = np.where([len(tr_b[b]) > 0 for b in B], p, 0.0)
    for b, pb in zip(B, p):
        if pb > 0 and len(tr_b[b]) == 0:
            print(f'ABORT: bucket {b} has target {pb} but no samples', flush=True); sys.exit(3)
    p = p / p.sum()
    # ---- share tables (printed BEFORE training) ----
    fam_of = lambda b: b.split('/')[0]
    mw = {b: float(d['w'][tr_b[b]].mean()) if len(tr_b[b]) else 0.0 for b in B}
    lw = np.array([p[i] * mw[b] for i, b in enumerate(B)]); lw = lw / lw.sum()
    rows = []
    for i, b in enumerate(B):
        rows.append(dict(bucket=b, n_train=int(len(tr_b[b])), n_val=int(len(va_b[b])), draw=round(100 * p[i], 3), loss=round(100 * lw[i], 3), mean_w=round(mw[b], 3),
                         passes=round(a.steps * a.bs * p[i] / max(1, len(tr_b[b])), 2)))
    fams = sorted({fam_of(b) for b in B}, key=lambda f: r1data.FAMS.index(f))
    famt = {f: dict(draw=round(sum(r['draw'] for r in rows if fam_of(r['bucket']) == f), 2), loss=round(sum(r['loss'] for r in rows if fam_of(r['bucket']) == f), 2)) for f in fams}
    ph = d['phase']; man_loss = 0.0
    for i, b in enumerate(B):
        if len(tr_b[b]):
            ii = tr_b[b]; man_loss += lw[i] * float((d['w'][ii] * (d['man'][ii] > 0)).sum() / d['w'][ii].sum())
    print('BUCKET TABLE (draw %, loss %, mean weight, passes over the bucket in this run)', flush=True)
    for r in rows:
        print('  ' + json.dumps(r), flush=True)
    print('FAMILY TABLE', json.dumps(famt), f'turn-around(man) loss share {100 * man_loss:.1f}%', flush=True)
    log = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), args=vars(a), env=dict(PYTHONIOENCODING=os.environ.get('PYTHONIOENCODING'), EXPERT_FIX11=scen.EXPERT_FIX11,
               CTRL_FIX9=scen.CTRL_FIX9, UNS_WIDE12=scen.UNS_WIDE12, ALLWAY13=scen.ALLWAY13), init='random (from scratch)', cfg=dict(student_s.CFG),
               inputs=dict(files=[f[0] for f in files], shares=a.shares, shares_created=SH.get('created')), file_stats=fstats,
               bucket_table=rows, family_table=famt, man_loss_share=round(100 * man_loss, 2), n_train=int((~val).sum()), n_val_pool=int(val.sum()), vals=[])
    if max(v['loss'] for v in famt.values()) > a.max_share:
        print(f'ABORT: a family exceeds {a.max_share}% of the expected loss', flush=True); json.dump(log, open(a.out.replace('.pt', '_log.json'), 'w'), indent=1); sys.exit(3)
    if a.dry:
        json.dump(log, open(a.out.replace('.pt', '_dry.json'), 'w'), indent=1); print('dry run done', flush=True); sys.exit(0)
    # ---- fixed val set drawn with the same bucket shares ----
    vr = np.random.default_rng(12345); vi = []
    for i, b in enumerate(B):
        k = int(round(a.val_n * p[i]))
        if k and len(va_b[b]):
            vi.append(vr.choice(va_b[b], size=k, replace=len(va_b[b]) < k))
    va_idx = np.sort(np.concatenate(vi))
    cfg = dict(student_s.CFG); net = Student(**cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(1000 + a.seed)
    tr_list = [tr_b[b] for b in B]

    def make_batch():
        cnt = rng.multinomial(a.bs, p)
        ii = np.sort(np.concatenate([tr_list[i][rng.integers(len(tr_list[i]), size=c)] for i, c in enumerate(cnt) if c]))
        toks, pad = train_s.tokens_s(d, ii, noise=0.2, drop=0.05, speed_noise=a.speed_noise)
        return toks, pad, torch.from_numpy(d['wps'][ii]), torch.from_numpy(d['w'][ii]), torch.from_numpy(d['phase'][ii])

    q = queue.Queue(maxsize=3); stop_ev = threading.Event()

    def worker():
        while not stop_ev.is_set():
            q.put(make_batch())
    if a.prefetch:
        th = threading.Thread(target=worker, daemon=True); th.start()

    def evaluate(net=net):
        net.eval(); errs, L, Wt, pacc = [], 0.0, 0.0, []
        with torch.no_grad():
            for k in range(0, len(va_idx), 2048):
                ii = va_idx[k:k + 2048]; toks, pad = train_s.tokens_s(d, ii); y = torch.from_numpy(d['wps'][ii]); wt = torch.from_numpy(d['w'][ii])
                pred, logit = net(toks, pad, with_aux=True)
                ce = torch.nn.functional.cross_entropy(logit, torch.from_numpy(d['phase'][ii]), reduction='none')
                L += float((((pred - y).abs().mean(dim=(1, 2)) + a.aux_weight * ce) * wt).sum()); Wt += float(wt.sum())
                errs.append((pred - y).norm(dim=-1).numpy()); pacc.append(logit.argmax(1).numpy() == d['phase'][ii])
        err = np.concatenate(errs); vb = d['bucket'][va_idx]; pa = np.concatenate(pacc)
        net.train()
        return dict(val_loss=round(L / Wt, 5), val_ade=round(float(err.mean()), 4), val_fde=round(float(err[:, -1].mean()), 4), val_phase_acc=round(float(pa.mean()), 4),
                    val_ade_by_bucket={b: round(float(err[vb == i].mean()), 3) for i, b in enumerate(B) if (vb == i).any()})

    if a.ref:
        c = torch.load(a.ref, map_location='cpu', weights_only=False); rn = Student(**c['cfg']); rn.load_state_dict(c['state'])
        log['ref'] = dict(ckpt=a.ref, **evaluate(rn)); print('REF', json.dumps(log['ref']), flush=True)
    net.train(); t_train = time.time(); tl = []
    for step in range(1, a.steps + 1):
        toks, pad, y, wt, phz = q.get() if a.prefetch else make_batch()
        pred, logit = net(toks, pad, with_aux=True)
        ce = torch.nn.functional.cross_entropy(logit, phz, reduction='none')
        loss = ((pred - y).abs().mean(dim=(1, 2)) * wt).sum() / wt.sum() + a.aux_weight * (ce * wt).sum() / wt.sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tl.append(loss.item())
        over = (time.time() - t_train) / 60 > a.minutes
        if step % a.val_every == 0 or step == a.steps or over or step == 100:
            row = dict(step=step, train_loss=round(float(np.mean(tl)), 5), lr=round(sched.get_last_lr()[0], 7), minutes=round((time.time() - t_train) / 60, 2), **evaluate())
            tl = []; log['vals'].append(row); print(json.dumps(row), flush=True)
            torch.save(dict(state=net.state_dict(), cfg=cfg, args=vars(a), epoch=step, step=step, init=None, max_obj=scen.MAX_OBJ), a.out)
            if a.snap_every and step % a.snap_every == 0:
                torch.save(dict(state=net.state_dict(), cfg=cfg, args=vars(a), epoch=step, step=step, init=None, max_obj=scen.MAX_OBJ), a.out.replace('.pt', f'_st{step}.pt'))
            log['train_minutes'] = round((time.time() - t_train) / 60, 2); log['steps_done'] = step
            json.dump(log, open(a.out.replace('.pt', '_log.json'), 'w'), indent=1)
        if over:
            print('time budget reached', flush=True); break
    stop_ev.set()
    log['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); json.dump(log, open(a.out.replace('.pt', '_log.json'), 'w'), indent=1)
    print('DONE TRAIN', a.out, log.get('steps_done'), 'steps', log.get('train_minutes'), 'min', flush=True)
