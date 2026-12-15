"""e1: classify every expert failure (diag/e1_fail_<suite>.json) into a cause. -> diag/e1_cause_table.csv, diag/e1_causes.json
Rules (applied in order; written before the fixes were measured):
 collisions: ped walking into the stopped ego after waiting (squeeze, ego < 0.5 m/s)      -> sim_ped_squeeze      (sim artifact)
             Y/5 (GWorld unseen) car crash with a NON-opposite same-phase approach           -> y5_no_yield_rule      (expert/NPC rule gap)
             scen car crash, other = rude NPC that crossed its give-way line                 -> rude_violator         (scorer: attribution)
             scen car crash, both on stop-sign approaches, equal priority                    -> equal_prio_stop_rule  (expert/NPC rule gap)
             NPC hit the (nearly) stopped ego                                                -> hit_while_stopped     (correctly not at fault)
             else                                                                           -> gap_or_contact_other  (expert misjudgment, unresolved)
 timeouts:   ego and its culprit wait for each other (culprit waits for the ego)             -> deadlock_mutual_yield (expert)
             culprit chain is a loop of NPCs / ends at an NPC held at its own line / NPC stuck in the box -> npc_gridlock (sim)
             zone blocked by >= 2 cars at once                                               -> zone_multi (mostly gridlock spill-over)
             ego still moving at the end, or lawfully waiting (signal / left-turn gap / slow queue) on a 60 s signal-map episode -> time_budget (scorer)
             visibility / pedestrian / turn-around manoeuvre                                 -> vis_wait / ped_wait / maneuver_stuck
"""
import csv, json, collections, time

GROUP = dict(sim_ped_squeeze='시뮬', npc_gridlock='시뮬', zone_multi='시뮬(추정)', y5_no_yield_rule='규칙(선생님+NPC)', equal_prio_stop_rule='규칙(선생님+NPC)',
             deadlock_mutual_yield='선생님', rude_violator='채점', time_budget='채점', hit_while_stopped='정상(과실 아님)',
             gap_or_contact_other='선생님(미해결)', vis_wait='선생님(미해결)', ped_wait='시뮬/선생님(미해결)', maneuver_stuck='선생님(미해결)', other='기타')


def cause(r):
    o = r['out']; c = r.get('coll') or {}
    if o in ('fault', 'unavoid'):
        if c.get('type') == 'collision_ped' and c.get('p_wait', 0) >= 4.0 and abs(c.get('ego_v_prev') or 0) < 0.5:
            return 'sim_ped_squeeze'
        if c.get('type') == 'collision_ped':
            return 'gap_or_contact_other'
        if c.get('why') == 'hit while stopped' or c.get('why') == 'rear-ended':
            return 'hit_while_stopped'
        if r['kind'] == 'night':
            ex, ox = c.get('ego_x') or {}, c.get('o_x') or {}
            if ex.get('ain') != ox.get('ain') and ex.get('opp') != ox.get('ain') and ox.get('opp') != ex.get('ain'):
                return 'y5_no_yield_rule' if r['what'] in ('yjunc', 'five') else 'gap_or_contact_other'
            return 'gap_or_contact_other'
        if c.get('o_pers') == 'rude':
            return 'rude_violator'
        ez, oz = c.get('ego_zone') or {}, c.get('o_zone') or {}
        if ez.get('stop') and oz.get('stop') and not ez.get('fcfs') and c.get('ego_prio') == c.get('o_prio'):
            return 'equal_prio_stop_rule'
        return 'gap_or_contact_other'
    if o == 'timeout':
        b = r.get('end_bind') or {}; ch = [str(x) for x in (b.get('chain') or [])]
        k = b.get('kind')
        if b.get('mutual') or (ch and ch[-1] == 'ego'):
            return 'deadlock_mutual_yield'
        if k == 'maneuver':
            return 'maneuver_stuck'
        if r['still_s'] < 3.0:
            return 'time_budget'
        if any(x.startswith('loop') for x in ch) or (ch and ch[-1] == 'zone'):
            return 'npc_gridlock'
        if r['kind'] == 'night':
            if k in ('light', 'left_busy', 'free'):
                return 'time_budget'
            if k == 'car' and ch and ch[-1] == 'moving':
                return 'time_budget'
            if k == 'car':
                return 'npc_gridlock'   # NPCs standing inside the box (chain ends at a car held by something that is not a car)
            if k == 'ped':
                return 'ped_wait'
        if k == 'zone_multi':
            return 'zone_multi'
        if k == 'zone_visibility':
            return 'vis_wait'
        if k == 'ped':
            return 'ped_wait'
        if k in ('car', 'zone_car') and ch and ch[-1] == 'moving':
            return 'time_budget'
        if k == 'car' and ch and ch[-1] == 'other':
            return 'npc_gridlock'
        if k == 'stop_sign':
            return 'time_budget'
        return 'other'
    return 'other'


if __name__ == '__main__':
    rows = []
    for su in ('evalr1', 'int2'):
        d = json.load(open(f'diag/e1_fail_{su}.json', encoding='utf-8'))
        for r in d['rows']:
            fam = r['slice'].split('_')[0]
            fam = dict(new='unseen', uns2='uns', y2='y5').get(fam, fam)
            rows.append(dict(suite=su, family=fam, slice=r['slice'], seed=r['seed'], out=r['out'], cause=cause(r), group=GROUP[cause(r)],
                             still_s=r['still_s'], end_kind=(r.get('end_bind') or {}).get('kind'), chain=' '.join(map(str, (r.get('end_bind') or {}).get('chain') or [])),
                             coll_why=(r.get('coll') or {}).get('why'), other=(r.get('coll') or {}).get('o_pers')))
    with open('diag/e1_cause_table.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    C = collections.Counter((r['suite'], r['family'], r['out'], r['cause']) for r in rows)
    tot = collections.Counter((r['suite'], r['cause']) for r in rows)
    ex = collections.defaultdict(list)
    for r in rows:
        if len(ex[r['cause']]) < 5:
            ex[r['cause']].append(f"{r['slice']}:{r['seed']}")
    json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), inputs=['diag/e1_fail_evalr1.json', 'diag/e1_fail_int2.json'],
                   by=[dict(suite=k[0], family=k[1], out=k[2], cause=k[3], n=v) for k, v in sorted(C.items())],
                   totals=[dict(suite=k[0], cause=k[1], n=v) for k, v in sorted(tot.items())], examples=ex),
              open('diag/e1_causes.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for su in ('evalr1', 'int2'):
        print(su, {c: n for (s, c), n in sorted(tot.items(), key=lambda x: -x[1]) if s == su})
