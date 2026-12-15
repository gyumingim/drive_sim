"""cyc11: stop-line approach samples in training files (files with the sdone bit). Per family (uns, clo-post-turn = clo & stop zone),
bins of stopd (distance front->line, m): count, mean |v|, label speed over the first 0.5 s, label length, share sdone=1.
python diag/c11_data.py FILE1,FILE2,...  -> diag/c11_data_counts.json"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.getcwd())
import scen

BINS = [-1, 0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30]
out = {}
for f in sys.argv[1].split(','):
    z = np.load(f)
    if 'sdone' not in z.files:
        out[f] = 'no sdone'; continue
    src = z['src']; sd = z['stopd']; cmd = z['cmd']; man = z['man']; v = np.abs(z['ego'][:, 3]); wps = z['wps']; sdn = z['sdone']
    pl = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(wps), 1, 2), np.float32), wps], 1), axis=1), axis=-1).sum(-1)
    v05 = np.linalg.norm(wps[:, 0], axis=-1) / 0.5
    r = dict(n=int(len(src)))
    for fam in ('uns', 'clo'):
        m = (src == scen.FAMILIES.index(fam)) & (cmd != scen.CMD_UTURN) & (man == 0) & (sd < 30)
        rows = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            b = m & (sd >= lo) & (sd < hi)
            if b.sum():
                rows.append(dict(d=f'{lo}..{hi}', n=int(b.sum()), v=round(float(v[b].mean()), 3), lab_v05=round(float(v05[b].mean()), 3),
                                 lab_len=round(float(pl[b].mean()), 3), sdone=round(float(sdn[b].mean()), 3),
                                 hold=int((b & (pl < 0.5) & (sdn < 0.5)).sum())))
        r[fam] = dict(n_zone=int(m.sum()), hold=int((m & (sd > -1) & (sd < 3) & (pl < 0.5) & (sdn < 0.5)).sum()), bins=rows)
    out[f] = r
    print(f, r['n'], json.dumps({k: (v['n_zone'], v['hold']) for k, v in r.items() if k != 'n'}), flush=True)
    for fam in ('uns', 'clo'):
        for b in r[fam]['bins']:
            print('   ', fam, json.dumps(b))
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), files=sys.argv[1], res=out), open('diag/c11_data_counts.json', 'w'), indent=1)
