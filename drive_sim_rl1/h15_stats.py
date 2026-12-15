"""cyc15: stats of a PERT15 npz: per-episode perturbation events, release outcome (stop violation), sample counts (pert codes) and
overshoot-correction / creep-label counts (train_s.py definitions on the wps_fix11 label).  python h15_stats.py X.npz [...]"""
import json, sys, numpy as np, scen
for f in sys.argv[1:]:
    info = json.load(open(f.replace('.npz', '_info.json')))
    d = np.load(f); lab = d['wps_fix11']
    plen = np.linalg.norm(np.diff(np.concatenate([np.zeros((len(lab), 1, 2), np.float32), lab], 1), axis=1), axis=-1).sum(-1)
    base = (d['src'] == scen.FAMILIES.index('clo')) & (d['man'] == 0) & (d['cmd'] != scen.CMD_UTURN) & (d['sdone'] < 0.5)
    sd, vv = d['stopd'], np.abs(d['ego'][:, 3])
    oc = base & (sd > -1.5) & (sd < 0.6) & (plen < 0.5); cr = base & (sd > -1.5) & (sd < 3) & (vv < 1.0) & (plen >= 0.5) & (plen < 1.5)
    pe = info['pert_episodes']; app = [q for q in pe if q['log']]
    rel = [q for q in app if any(e['k'].endswith('_off') for x in q['log'] for e in x['ev'])]
    kinds = {}
    for q in app:
        for x in q['log']:
            for e in x['ev']:
                kinds[e['k']] = kinds.get(e['k'], 0) + 1
    viol_rel = sum(q['stop_viol'] > 0 for q in rel)
    print(json.dumps(dict(file=f, eps=len(pe), post_turn_approaches=len(app), released=len(rel), released_viol=viol_rel,
                          released_ok_pct=round(100 * (1 - viol_rel / max(len(rel), 1)), 1), viol_any_ep=sum(q['stop_viol'] > 0 for q in pe),
                          coll=sum(q['coll_car'] > 0 for q in pe), completed=sum(q['completed'] for q in pe), events=kinds,
                          samples=int(len(lab)), pert_samples=info.get('pert15_samples'), overshoot_corr=int(oc.sum()), creep_label=int(cr.sum()),
                          overshoot_corr_in_perturbed_eps=int((oc & np.isin(d['episode'], [q['seed'] for q in app])).sum()))))
