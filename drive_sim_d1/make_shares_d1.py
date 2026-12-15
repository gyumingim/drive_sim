"""d1 shares + manifests per arm (decisions.md section 5). BASE = r2 bucket_draw unchanged. Writes logs/shares_<arm>.json, logs/manifest_<arm>.json.
python make_shares_d1.py [--dis 0|1]"""
import argparse, json, os, time
CORE = [('data/d1_map_e.npz', ''), ('data/d1_map_d.npz', 'dag'), ('data/d1_scen_e.npz', ''), ('data/d1_scen_d.npz', 'dag'),
        ('data/d1_uns_aw.npz', 'dag'), ('data/d1_uns_wide.npz', ''), ('data/d1_h15.npz', 'dag'), ('data/d1_obs_d.npz', 'dag')]
MC = [('data/d1_mine.npz', 'mine'), ('data/d1_cf.npz', 'cf')]
PERS = [('data/d1_pers_e.npz', 'pers'), ('data/d1_pers_d.npz', 'pers')]
DIS = [('data/d1_dis_e.npz', 'dis'), ('data/d1_dis_d.npz', 'dis')]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dis', type=int, default=0); a = ap.parse_args()
    r2 = json.load(open('logs/shares_r2_copy.json', encoding='utf-8')); base = {k: round(v * 100, 4) for k, v in r2['bucket_draw'].items()}
    def mv(d, frm, to, x):
        d = dict(d); d[frm] = round(d[frm] - x, 4); d[to] = round(d.get(to, 0) + x, 4); return d
    mc = mv(mv(mv(base, 'uns/other', 'uns/mine', 3.0), 'uns/other', 'uns/cf', 2.0), 'rot/other', 'rot/mine', 1.0)
    al = mv(mv(mc, 'uns/other', 'uns/pers', 3.0), 'rot/other', 'rot/pers', 1.0)
    if a.dis:
        al = mv(mv(al, 'uns/other', 'uns/dis', 2.0), 'obs/other', 'obs/dis', 1.0)
    arms = dict(base=(base, CORE, 0.0), p=(base, CORE, 0.05), mc=(mc, CORE + MC, 0.0), all=(al, CORE + MC + PERS + (DIS if a.dis else []), 0.05))
    now = time.strftime('%Y-%m-%d %H:%M:%S'); S = 'drive_sim_d1/'
    for k, (sh, files, pw) in arms.items():
        assert abs(sum(sh.values()) - 100) < 1e-6, (k, sum(sh.values()))
        json.dump(dict(created=now, arm=k, pred_w=pw, dis=a.dis, loss_mult=r2['loss_mult'], loss_mult_note='r2 recipe: fixed family loss multipliers (s12 src_mult), before the x6 cap', inputs=['logs/shares_r2_copy.json (r2 bucket_draw)', 'decisions.md section 5'],
                       bucket_draw={b: v / 100 for b, v in sh.items()}, change_vs_base={b: round(sh.get(b, 0) - base.get(b, 0), 4) for b in set(sh) | set(base) if abs(sh.get(b, 0) - base.get(b, 0)) > 1e-9}),
                  open(f'logs/shares_{k}.json', 'w'), indent=1)
        json.dump(dict(created=now, arm=k, files=[dict(file=S + f, tag=t) for f, t in files]), open(f'logs/manifest_{k}.json', 'w'), indent=1)
        print(k, 'pred_w', pw, json.dumps({b: round(sh.get(b, 0) - base.get(b, 0), 2) for b in sh if abs(sh.get(b, 0) - base.get(b, 0)) > 1e-9}))
