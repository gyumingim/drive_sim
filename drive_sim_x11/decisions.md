# cyc11 decisions (written before any cyc11 training / gate / final result)

## 2026-12-10 17:27 — cause, arms, data, gate, adoption rule
Written after Phase-1 diagnosis (diag seeds 71M only, `diag/cyc11_diag.md`), BEFORE any cyc11 training, gate or 930000.. run.
Includes the user's direction update (17:1x): prefer data-based fixes over loss-weight hacks, no new hand-made features
unless info is missing, add a "data-scale" arm, generalisation check on unseen road types, report data size and steps.

0. **Cause (evidence in diag/cyc11_diag.md)**: no sim/scoring bug found (zone keys, stop_done bit, sign perception all correct after the
   turnaround; violation = never |v| < 0.25 m/s inside [line-3, line+1]). s9 creeps through the stop window at 0.26-0.28 m/s (12/13 post-turn
   violations, uns 0.30-0.42) because its plan stays 0.6-0.9 m long (> 0.5 m controller deadzone) where the expert plans 0.2-0.45 m.
   The expert itself only stops because its IDM creep plan drops below the 0.5 m deadzone at d ~ 0.75 m: labels at d 0.5-1 m straddle 0.5 m
   (median 0.45-0.55, 24-63 % below 0.5), and expert-driven data has no samples at d < 0.5 m before the stop (the region where s9 then creeps).
   The student does use the inputs (sdone toggle -> 8.6 m plan, stopd +-1 m -> 1.1 / 0.48 m) -> information is not missing, no new feature.
   Teacher takeover at d < 2.5 m: 141/141 ok, 0 violations (clo); uns 84/101 ok, 0 violations.
1. **Code** x11 = x10 + `scen.EXPERT_FIX11` (default OFF): while a stop-sign zone is not yet done, the expert label positions are capped at
   front = line - 0.8 m (`STOP_BACK11`) -> label < 0.5 m from d ~ 1.3 m and a hold (zero) label after that point. Label/data change only.
   `gen_s DUAL11` stores both labels (`wps`, `wps_fix11`), `train_s --zero_old_stop` (old-label stop-zone samples, -1.5<stopd<3, sdone 0, uns/clo, weight 0).
   Expert check (diag 71M, 150 clo + 150 uns): OFF vs ON outcomes clo 150/150 ok both, 0 viol both; uns ok 116 vs 117 (fault 1 vs 0), 0 viol both.
   Student driving, scoring, controller, nav unchanged (EXPERT_FIX11 off in all evaluation).
2. **Warm start = s9** (`data/student_s9.pt`) for every arm. Old data = the s9 recipe list (x10 control list incl. c10_e0, s8s0_d1, c10_d0, c10_d1).
3. **New data** (new seeds; all with the s9 code):
   - `c11_d0` DAgger 1000 eps, s9 policy, s8 family mix (uns,uns,rot,obs,obs,clo,clo,clo,aly,sch), map_frac 0.15, seeds 60,000,000.., dual labels.
   - `c11_x1` DAgger 1000 eps, s9 policy, ALL 6 families uniform, map_frac 0.3 (procedural base maps, personality mix PMIX), seeds 61,000,000..
   - `c11_x2` expert 1000 eps (noise levels 0/0.5/1.0), all 6 families uniform, map_frac 0.3, seeds 62,000,000..
4. **Arms** (same start, same lr 4e-4, max 1000 steps, 35-min cap, actual steps recorded; 3 runs at a time, 5 threads each):
   - **ctl** (c11c_sN): old + c11_d0, labels `wps`. recent = last 2 files (c10_d1, c11_d0), recent_frac 0.5.
   - **fix** (c11f_sN): same files as ctl; `--label_key wps_fix11` (new labels on c11_d0) + `--zero_old_stop 1`. Nothing else.
   - **data-scale** (c11x_sN): old + c11_d0 + c11_x1 + c11_x2 (3x new episodes, every family + base maps, no failure-type oversampling),
     labels `wps`, recent = last 4 files (c10_d1, c11_d0, c11_x1, c11_x2), recent_frac 0.5.
   - **2 training seeds per arm** (0, 1), not 3: compute (3 arms x 2 = 6 runs, ~1 h of CPU). All seeds share the same new data files
     (seed = training seed only) -> data-sampling variance is NOT in the seed spread.
   Weights: common_s8.sh W unchanged (product cap x6, family share < 35 %); dry-run loss-share table printed first (logs/c11*_dry.txt).
5. **Gate = gate3 (x9 rules, unchanged, target clo) vs s9_ref11** (s9 re-run with x11 code on dev 900050..099, uns 900000..049, clo ext 905000..149).
   Night fixed suites: run only for candidates that pass the scen part; s9 reference night = x10 c10c_s1 night result (same checkpoint, code path
   unchanged since x10) — reused, not re-run.
6. **Adoption rule**: among the 6 candidates with GATE PASS vs s9_ref11, adopt the highest dev success total (rot+uns(100)+obs+clo(200)+aly+sch);
   ties -> fewer post-turn stop violations (dev clo 200). None passes -> s9 stays official baseline; best is reported as provisional.
7. **Effect claims** (final 930000..199 only): "X reduces post-turn stop violations vs control" only if BOTH seeds of X have fewer violations than
   the paired control seed AND the arm mean is lower; otherwise "not shown". Same rule for uns stop violations and car collisions. Other families:
   paired McNemar (arm seed vs paired control seed), no multiple-test correction -> marked 추정.
8. **Final**: 930000..199 (200/family) for expert, s9, s2 and all 6 checkpoints; 920000..199 for continuity (6 checkpoints; s9/s2/expert from x10
   reused when the code path is unchanged). **Generalisation**: night sets orig, tee, skew, narrow, double, curve (seen road types) + yjunc, five
   (unseen road types, eval-only) for s9, s2 and all 6 checkpoints; report the seen - unseen success gap per arm. Final seeds choose nothing.

## 2026-12-10 18:11 — process changes (before any gate / final result of a cyc11 checkpoint)
- Name: the data-scale arm checkpoints are `c11s_sN` (not c11x_sN as written at 17:27).
- Steps: seed 0 ctl/fix ran 997 / 998 of 1000 steps (35-min cap). Seed-1 ctl/fix were started at 18:10 with the 35-min cap and killed after
  ~20 s (still loading data) and restarted with a **50-min cap** (more eval contention in round B); c11s_s1 also gets 50 min. Max steps stay 1000.
  Actual steps are reported per checkpoint.

## 2026-12-10 18:27 — compute cuts (before any final result of a cyc11 checkpoint; c11c_s0 / c11f_s0 gate scen parts known)
- Generalisation sets reduced to seen junction maps tee, skew, double (50 each) + unseen yjunc, five (50 each) — same map type (junctions), CPU.
- 920000 continuity: clo family only (turnaround / post-turn stop) for the 6 checkpoints; s9 / s2 / expert reuse x10 results (identical code path checked: s9 gate re-run 500/500 same).

## 2026-12-10 19:50 — gate results (appended after the gate; rules above unchanged)
- c11c_s0 FAIL (scen: clo 188->185); c11s_s0 FAIL (scen: clo at-fault 4 > 1+1, post-turn car collisions after a valid stop).
- c11f_s0 PASS (dev 464), c11c_s1 PASS (463), c11f_s1 PASS (475), c11s_s1 PASS (464) — all incl. night suites (persbig 1.4 / 1.8 / 1.9 / 1.6 %).
- Rule 6: **adopt c11f_s1** (fix arm, seed 1; dev total 475) -> new official baseline s10 = `data/student_s10.pt`.
- Rule 7 (final 930000): fix post-turn stop violations 2 / 1 vs paired control 21 / 2, mean 1.5 < 11.5 -> "reduces" (seed-1 difference tiny).
  scale 0 / 8 vs 21 / 2 -> not shown. Car collisions post-turn: fix 0 / 1 vs ctl 1 / 0 -> not shown.
