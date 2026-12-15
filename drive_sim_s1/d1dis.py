"""d1 STEP 0: distractor sensitivity test (rules: decisions.md section 3, written before any result).
Seeds 6,400,000,000+ (fresh), EVAL-R2-shaped scenario slices (scenario families + all-way + Y/5 'uny'; signalised GMaps slices not included).
1) expert check: expert on the base world vs the same world + distractors (distractor draw k = 1..3); every step's plan must match
   (max |diff| <= 1e-6) and the outcome must match -> the first k that passes is THE distractor set of that seed; none -> seed dropped (counted).
2) per student (r2_s3/s4/s5) on the kept seeds:  A base,  B + distractors (per-step probes: plan with distractor tokens hidden, plan with
   0.1 m input noise = per-step floor),  C base with the ego start moved 2 cm (outcome noise floor).
python d1dis.py --students a.pt,b.pt,c.pt --names r2_s3,r2_s4,r2_s5 --out data/dis/dis_r2.json --procs 10"""
import argparse, json, os, sys, time
import numpy as np
from multiprocessing import Pool
import d1run

B = 6_400_000_000
SLICES = [('obs_h', 'obs', True, '', 40), ('obs_t', 'obs', False, '', 40), ('uns_h', 'uns', True, '', 60), ('uns_t', 'uns', False, '', 60),
          ('uns_aw', 'uns', False, 'allstop', 80), ('uny', 'uny', False, '', 100), ('rot_h', 'rot', True, '', 30), ('rot_t', 'rot', False, '', 30),
          ('clo_h', 'clo', True, '', 20), ('clo_t', 'clo', False, '', 20), ('aly_h', 'aly', True, '', 20), ('aly_t', 'aly', False, '', 20),
          ('sch_h', 'sch', True, '', 20), ('sch_t', 'sch', False, '', 20)]


def dis_cfg(seed, k):
    g = np.random.default_rng(int(seed) % (2 ** 31) * 3 + k)
    return dict(seed=k, park=int(g.integers(1, 4)), cone=int(g.integers(0, 3)), leave=int(g.integers(1, 3)) if k < 3 else 0, walk=int(g.integers(1, 4)))   # 3rd draw: no leaving cars


def expert_job(a):
    sl, fam, held, ctrl, seed = a
    try:
        base = d1run.run_ep(fam, seed, held, ctrl, '', record_plans=True)
        tries = []
        for k in (1, 2, 3):
            cfg = dis_cfg(seed, k)
            r = d1run.run_ep(fam, seed, held, ctrl, '', dis=cfg, record_plans=True)
            P0, P1 = base['plans'], r['plans']
            n = min(len(P0), len(P1))
            dmax = max([float(np.abs(P0[i] - P1[i]).max()) for i in range(n)] + [0.0])
            first = next((i for i in range(n) if float(np.abs(P0[i] - P1[i]).max()) > 1e-6), None)
            same = len(P0) == len(P1) and dmax <= 1e-6 and r['out'] == base['out']
            tries.append(dict(k=k, cfg=cfg, n_dis=r['n_dis'], same=same, first_diff_step=first, dmax=round(dmax, 4), out=r['out']))
            if same:
                break
        ok = next((t for t in tries if t['same']), None)
        return dict(sl=sl, fam=fam, held=held, ctrl=ctrl, seed=seed, base_out=base['out'], tries=tries, dis=ok['cfg'] if ok else None)
    except Exception as e:
        import traceback
        return dict(sl=sl, seed=seed, error=repr(e)[:300], trace=traceback.format_exc()[-800:])


def stu_job(a):
    sl, fam, held, ctrl, seed, cfg, ck, name = a
    try:
        A = d1run.run_ep(fam, seed, held, ctrl, ck)
        Bq = d1run.run_ep(fam, seed, held, ctrl, ck, dis=cfg, probe=True)
        C = d1run.run_ep(fam, seed, held, ctrl, ck, eps=0.02)
        pr = Bq.pop('probe'); dd, df, nr = np.array(pr['dd']), np.array(pr['df']), np.array(pr['near'], bool)
        st = dict(n=len(dd), n_near=int(nr.sum()))
        for th in (0.5, 1.0):
            st[f'dis_gt{th}'] = int((dd > th).sum()); st[f'flo_gt{th}'] = int((df > th).sum())
            st[f'dis_gt{th}_near'] = int((dd[nr] > th).sum()); st[f'flo_gt{th}_near'] = int((df[nr] > th).sum())
        st['dis_mean'] = round(float(dd.mean()), 4) if len(dd) else 0.0; st['flo_mean'] = round(float(df.mean()), 4) if len(df) else 0.0
        return dict(sl=sl, fam=fam, seed=seed, name=name, A=A['out'], B=Bq['out'], C=C['out'], steps=st, n_dis=Bq['n_dis'],
                    evB=Bq['events'], evA=A['events'])
    except Exception as e:
        import traceback
        return dict(sl=sl, seed=seed, name=name, error=repr(e)[:300], trace=traceback.format_exc()[-800:])


def summarize(rows, exp):
    out = {}
    for name in sorted({r['name'] for r in rows}):
        R = [r for r in rows if r['name'] == name and 'error' not in r]
        n = len(R); s = {}
        s['n'] = n
        s['flip_AB'] = sum(r['A'] != r['B'] for r in R); s['flip_AC'] = sum(r['A'] != r['C'] for r in R)
        a = sum((r['A'] != r['B']) and (r['A'] == r['C']) for r in R); b = sum((r['A'] == r['B']) and (r['A'] != r['C']) for r in R)
        s['flip_p'] = round(d1run.mcnemar(a, b), 4); s['flip_disc'] = [a, b]
        fa = sum(r['A'] == 'fault' for r in R); fb = sum(r['B'] == 'fault' for r in R)
        x = sum(r['B'] == 'fault' and r['A'] != 'fault' for r in R); y = sum(r['A'] == 'fault' and r['B'] != 'fault' for r in R)
        s.update(fault_A=fa, fault_B=fb, fault_p=round(d1run.mcnemar(x, y), 4), fault_disc=[x, y])
        tot = {k: sum(r['steps'][k] for r in R) for k in R[0]['steps'] if k not in ('dis_mean', 'flo_mean')} if R else {}
        s['steps'] = tot
        if tot:
            for th in ('0.5', '1.0'):
                s[f'rate_dis_{th}'] = round(tot[f'dis_gt{th}'] / max(1, tot['n']), 4); s[f'rate_flo_{th}'] = round(tot[f'flo_gt{th}'] / max(1, tot['n']), 4)
                s[f'rate_dis_{th}_near'] = round(tot[f'dis_gt{th}_near'] / max(1, tot['n_near']), 4); s[f'rate_flo_{th}_near'] = round(tot[f'flo_gt{th}_near'] / max(1, tot['n_near']), 4)
        s['by_slice_flip'] = {sl: [sum(r['A'] != r['B'] for r in R if r['sl'] == sl), sum(r['A'] != r['C'] for r in R if r['sl'] == sl), sum(r['sl'] == sl for r in R)]
                              for sl in sorted({r['sl'] for r in R})}
        out[name] = s
    E = [e for e in exp if 'error' not in e]
    out['expert'] = dict(n=len(E), kept=sum(e['dis'] is not None for e in E), dropped=sum(e['dis'] is None for e in E),
                         first_try_same=sum(e['tries'][0]['same'] for e in E),
                         by_slice={sl: [sum(e['dis'] is not None for e in E if e['sl'] == sl), sum(e['sl'] == sl for e in E)] for sl in sorted({e['sl'] for e in E})},
                         changed_with=dict(leave=sum(1 for e in E for t in e['tries'] if not t['same'] and t['n_dis']['leave'] > 0),
                                           any=sum(1 for e in E for t in e['tries'] if not t['same'])))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--students', required=True); ap.add_argument('--names', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=10); ap.add_argument('--scale', type=float, default=1.0)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    jobs = []
    for i, (sl, fam, held, ctrl, n) in enumerate(SLICES):
        for j in range(max(1, int(round(n * a.scale)))):
            jobs.append((sl, fam, held, ctrl, B + 1_000_000 * i + j))
    ef = a.out.replace('.json', '_expert.json')
    if os.path.exists(ef):
        exp = json.load(open(ef))
    else:
        with Pool(a.procs) as p:
            exp = list(p.imap_unordered(expert_job, jobs, chunksize=1))
        json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), rows=exp), open(ef, 'w'), default=str)
        exp = exp
    exp = exp['rows'] if isinstance(exp, dict) else exp
    print('expert check', time.time() - t0, sum(e.get('dis') is not None for e in exp), '/', len(exp), flush=True)
    cks, names = a.students.split(','), a.names.split(',')
    sj = [(e['sl'], e['fam'], e['held'], e['ctrl'], e['seed'], e['dis'], ck, nm) for e in exp if e.get('dis') for ck, nm in zip(cks, names)]
    rows = []
    with Pool(a.procs) as p:
        for k, r in enumerate(p.imap_unordered(stu_job, sj, chunksize=1)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f'{k + 1}/{len(sj)} {time.time() - t0:.0f}s', flush=True)
    res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=dict(students=cks, names=names, slices=SLICES, seed0=B, scale=a.scale),
               summary=summarize(rows, exp), rows=rows, errors=[r for r in rows + exp if 'error' in r], seconds=round(time.time() - t0))
    json.dump(res, open(a.out, 'w'), default=str)
    print(json.dumps(res['summary'], indent=1, default=str)[:4000], flush=True)
