# Cycle 3 review brief (main session, 00:46 2026-12-10)
See cyc1_brief.md for project context. Since then:
- Cycle 1 (n1 danger DAgger) judged: no effect; r4 kept (cyc1_judge.md). User wanted special situations; drive_sim_x/ adds 6 scenario families (SCENARIOS.md).
- Cycle 2: s1 = new interface student (obj tokens, signed speed, turn command), warm from r4, trained on maps+scenarios. Held-out (900050-099): rot 82, uns 60, obs 0, dead-end 58 (turnaround 0/21), alley 100, school 100. Diagnosis drive_sim_x/diag/cyc2_diag.md: held-out params outside train range (harder side) + lateral imprecision + tiny data share.
- Cycle 3: s2 = widened ranges (obs/dead-end test now interpolation), lane-borrow x6 / turnaround x8 weights, MAX_OBJ 24->40, more DAgger epochs, warm from s1. Results in drive_sim_x/data/eval_s/{expert,s1,s2,s2_iter0,s2_iter1}.json, log drive_sim_x/data/s2_pipeline.txt:
  held-out success/all-coll: obs 0/84 -> 54/44 (all fails under-avoid); dead-end turnaround still 0/21 (now no collisions, timeouts: stands still or oscillates); uns 60->70; rot 82->82; alley/school 100.
  fixed suites: no regression; persbig at-fault r4 1.4, s1 1.6, s2 1.7 (discordant r4-only/s2-only 20/12 any-failure).
- Time now 00:46. No new training after 05:45; final frozen eval + report 05:45-08:20. ~1 h per cycle => ~4 cycles left at most.
Candidates for cycle 4+: (a) detour/return route as lane token near zone (diag fix #3); (b) turnaround: simplify expert maneuver (fewer segments) or a maneuver-phase token / sub-goal waypoints; (c) ablation to resolve cycle-3 confounds; (d) PDM-style safety wrapper (cyc1_papers.md); (e) 2nd training seed for variance.
