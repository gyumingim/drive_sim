import json, glob, os, zipfile, sys
S = sys.argv[1]
FAM = ['rot','uns','obs','clo','aly','sch']
out = []
for f in sorted(glob.glob(S + '/drive_sim*/data/*.npz')):
    if 'drive_sim_x16' in f: continue
    z = zipfile.ZipFile(f); keys = sorted(n[:-4] for n in z.namelist())
    info = f[:-4] + '_info.json'; I = json.load(open(info)) if os.path.exists(info) else {}
    argv = I.get('argv', [])
    out.append(dict(file=os.path.relpath(f, S).replace(chr(92), chr(47)), mb=round(os.path.getsize(f)/1e6),
        fix11='wps_fix11' in keys, fix10='wps_fix10' in keys, sdone='sdone' in keys, nav='nav' in keys, objs='objs' in keys,
        created=I.get('created'), code=I.get('code'), policy=I.get('policy'), episodes=I.get('episodes'), seed0=I.get('seed0'), samples=I.get('samples'),
        fams=I.get('fams'), map_frac=I.get('map_frac'), by_src=I.get('samples_by_src'), man=I.get('man_samples'),
        dual10=I.get('dual10'), dual11=I.get('dual11'), fix11_default=I.get('expert_fix11_default'), uns_wide12=I.get('uns_wide12'),
        allway13=I.get('allway13'), uns_ctrl13=I.get('uns_ctrl13'), pert14=I.get('pert14'), levels=I.get('levels'),
        argv=' '.join(argv)[:300], keys=[k for k in keys if not k.startswith('tab_')]))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for o in out:
    print(o['file'], o['mb'], 'fix11' if o['fix11'] else '', 'fix10' if o['fix10'] else '', 'sd' if o['sdone'] else '', 'nav' if o['nav'] else '', o['policy'], o['episodes'], o['samples'], o['fams'], o['map_frac'], o['by_src'], 'man', o['man'], 'd11', o['dual11'], 'f11def', o['fix11_default'], 'aw', o['allway13'], o['uns_ctrl13'], o['code'])
