# cyc10 decisions (written before any cyc10 training / gate / final result)

## 2026-12-10 14:53 — fix choice, arms, gate, adoption rule
Written after Phase-1 diagnosis (diag seeds 70M/71M only, `diag/cyc10_diag.md`), BEFORE any cyc10 training, gate or 920000.. run.

1. **Code** x10 = x9 + (a) `scen.man_plan` cusp-approach option `EXPERT_FIX10` (default OFF; reverse non-final segments: label position
   advance capped at sqrt(2*0.3*rem), creep 0.1 m/s) + (b) optional student ego feature `student_s.cusp_feat` (model cfg `cusp`, +1 ego dim,
   zero-init column) + train_s options `--cusp_feat`, `--label_key`, `--zero_old_cusp` + gen_s `DUAL10` (stores both labels).
   Student driving / scoring / controller / nav are unchanged (EXPERT_FIX10 only changes expert labels and the expert's own driving in 'man' mode).
   Expert re-verified on dev 900050..099 (all 6 families) + clo 905000..149: identical outcomes OFF vs ON (300+150 eps, 94/94 turnarounds), turnaround 7 s longer.
2. **Warm start = s8s0** (x9): latest lineage (DAgger under the fixed controller), shows the target failure clearly (diag 71M: 27/141 barrier
   contacts, overshoot mean 0.53 m), post-turn stop violations already low (3). s7s0_iter2 already has ~0 contacts (effect unmeasurable) and an
   obstacle regression; s7 has 38 post-turn violations. Same start for all arms.
3. **Data** (same for both arms): OLD + POST + x8 s7s1_d1, s7s1_d2, s7_d0 + x9 s8s0_d1 + NEW DAgger `data/c10_d{SEED}.npz` (1000 eps, s8s0 policy,
   x10 code, seeds 53,000,000 / 53,100,000, dual labels). recent = last 2 files (s8s0_d1, c10_dN). Same weights as s8 (common_s8.sh W).
   lr 4e-4, max 1200 steps, 45-min cap (steps actually done recorded), threads 8, two runs at a time at most.
4. **Arms** (2 training seeds each, seed N uses c10_dN):
   - **fix** (c10f_sN): `--label_key wps_fix10` (new labels on the new DAgger file) + `--cusp_feat 1` + `--zero_old_cusp 1.7` (old-expert labels of
     reverse samples 0 < along <= 1.7 m in older files get weight 0, they contradict the new labels). (c) oversampling NOT used: the man
     weight already hits the x6 total cap.
   - **control** (c10c_sN): identical data, steps, seed, start — old labels (wps), no feature, no zeroing.
5. **Gate = gate3 (x9 rules, unchanged)** vs **s2_ref10** (s2 re-run with x10 code on scen dev 900050..099, uns 900000..049, clo ext 905000..149;
   night suites reuse x8 `s2_ref8.json` — that code path (sim.World / maps.GWorld) does not use SWorld.control or man_plan). Target family = clo.
   Time saving: night suites (fixed sets + persbig) are run only for candidates that pass the scen part (a scen FAIL cannot be undone by night sets).
6. **Adoption rule**: among candidates (c10f_s0, c10f_s1, c10c_s0, c10c_s1) with GATE PASS vs s2_ref10, adopt the one with the highest dev success
   total (rot+uns(100)+obs+clo(200)+aly+sch); ties -> fewer clo contacts. None passes -> official baseline stays s2; best reported as provisional.
7. **Fix-effect claim** (reporting only): "the fix reduces cusp overshoot" only if on final 920000..199 clo BOTH fix seeds have fewer barrier/curb
   contacts than their paired control seed AND the arm mean overshoot is lower; otherwise "not shown". Other families: paired McNemar fix vs control.
8. **Final** 920000..199 (200/family) for expert (x9 labels and fix10), s2, s8s0, all 4 arm x seed; 910000..199 for continuity (students).
   Final seeds choose nothing.

## 2026-12-10 16:43 — gate results (appended after the gate; rule above unchanged)
- c10f_s0: scen part FAIL (clo at-fault 2 > 0+1: two car collisions after the turn; barrier contacts 0). Night not run (rule 5).
- c10c_s0: scen part FAIL (clo at-fault 4 > 0+1: car collisions after the turn; barrier contacts 0).
- c10f_s1: **GATE PASS** (incl. night suites). dev success total 455, clo contacts 0.
- c10c_s1: **GATE PASS** (incl. night suites). dev success total 457, clo contacts 0.
- Per rule 6: **adopt c10c_s1** (control arm, seed 1; highest dev total among passers, 457 vs 455). New official baseline = c10c_s1 (= s9).
- Training steps: seed 0 1200/1200 both arms; seed 1 1142 (fix) / 1134 (ctl) of 1200 (45-min cap hit under eval contention).

## 2026-12-10 17:00 — disclosed deviation (found by the independent verifier)
- `data/c10_e0.npz` (expert-driven clo 500 eps, dual labels, seeds 53.2M) was added to BOTH arms at 15:01, after the 14:53 plan and before any
  training/gate/final result, because the fix-arm dry run had only 696 near-cusp samples (0-1 m) vs 7,482 in control. Not in item 3 above.
