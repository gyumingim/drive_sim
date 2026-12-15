"""e1 fixed evaluation sets (definitions ARE these lists; never change them).
EVAL-R2  : 4,0xx,xxx,xxx seeds, generated / run with the fixed sim (all adopted e1 flags ON).
FINAL-LOCK: 5,0xx,xxx,xxx seeds, same composition. Only its sha256 is recorded here; it is NOT run in e1
            ('touch only once, for the final model'). evalset.py refuses to run it unless FINAL_LOCK_UNSEAL=YES.
Slice tuple = (slice, family, kind, what, seed0, n, held, ctrl), same meaning as evalr1.SLICES."""
import hashlib, json


def make(B):
    S = [('obs_h', 'obs', 'scen', 'obs', B + 10_000_000, 300, True, ''), ('obs_t', 'obs', 'scen', 'obs', B + 11_000_000, 300, False, ''),
         ('uns_h', 'uns', 'scen', 'uns', B + 20_000_000, 500, True, ''), ('uns_t', 'uns', 'scen', 'uns', B + 21_000_000, 500, False, ''),
         ('uns_aw', 'uns', 'scen', 'uns', B + 22_000_000, 400, False, 'allstop'),
         ('rot_h', 'rot', 'scen', 'rot', B + 30_000_000, 250, True, ''), ('rot_t', 'rot', 'scen', 'rot', B + 31_000_000, 250, False, ''),
         ('clo_h', 'clo', 'scen', 'clo', B + 40_000_000, 300, True, ''), ('clo_t', 'clo', 'scen', 'clo', B + 41_000_000, 300, False, ''),
         ('aly_h', 'aly', 'scen', 'aly', B + 50_000_000, 250, True, ''), ('aly_t', 'aly', 'scen', 'aly', B + 51_000_000, 250, False, ''),
         ('sch_h', 'sch', 'scen', 'sch', B + 60_000_000, 250, True, ''), ('sch_t', 'sch', 'scen', 'sch', B + 61_000_000, 250, False, '')]
    S += [(f'sig_{m}', 'sig', 'night', m, B + 70_000_000 + 1_000_000 * i, 100, None, '') for i, m in enumerate(['tee', 'skew', 'double', 'narrow', 'curve'])]
    S += [('new_yjunc', 'unseen', 'night', 'yjunc', B + 80_000_000, 400, None, ''), ('new_five', 'unseen', 'night', 'five', B + 81_000_000, 400, None, '')]
    return S


EVAL_R2 = make(4_000_000_000)
FINAL_LOCK = make(5_000_000_000)
FLAGS = ['EXPERT_FIX_E1_MUTUAL', 'EXPERT_FIX_E1_PEEK', 'EXPERT_FIX_E1_EQSTOP', 'EXPERT_FIX_E1_UNJAM', 'EXPERT_FIX_E1_PEDPASS', 'EXPERT_FIX_E1_VIOL',
         'EXPERT_FIX_E1_GYIELD', 'EXPERT_FIX_E1_BUDGET']   # all ON for EVAL-R2 / FINAL-LOCK (fixed sim); CTRL_FIX9 on, other old flags off
CONFIG = dict(flags_on=FLAGS, ctrl_fix9=True, deadzone=0.5, defensive_gmaps=1, perception=True, code='drive_sim_e1 sim.py/scen.py/maps.py')


def digest(slices):
    seeds = [[sl, s0 + i] for sl, fam, kind, what, s0, n, held, ctrl in slices for i in range(n)]
    blob = json.dumps(dict(slices=slices, seeds=seeds, config=CONFIG), sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(blob).hexdigest(), len(seeds)


if __name__ == '__main__':
    for nm, s in (('EVAL-R2', EVAL_R2), ('FINAL-LOCK', FINAL_LOCK)):
        h, n = digest(s); print(nm, n, h)
