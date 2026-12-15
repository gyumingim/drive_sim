# cyc13 decisions (written BEFORE any Phase-0 result, any cyc13 training, gate or final result)

## 2026-12-10 23:25 — plan, branch rule, arms, data, eval sets, adoption rule

0. **Code x13** = x12 + `stopage.py` (ego-observable 'seconds stopped' per car token and for the ego; clip 10 s, /10) +
   `model.Student(stopage, stopage_zero)` (+1 car dim, +1 ego dim; zero-init columns via `student_s.warm_start` -> identical to s10 at start:
   self-test max plan diff 7.6e-6 m, `diag/c13_selftest.json`; online (every step) vs offline (every-2-step sample stream) feature max diff 0.01 = 0.1 s) +
   `train_s.py --stopage --stopage_zero --src_mult` + `scen.ALLWAY13` (training-only data option) + `scen.UNS_CTRL13` (eval slice: force 'allstop'
   on held=False uns geometry). With all flags off, uns maps are byte-identical to x12 (80 maps hashed, `/tmp` test, same md5).
   Sim / scoring / expert / controller unchanged. Every eval json records env flags (EXPERT_FIX10/11, CTRL_FIX9, UNS_WIDE12, ALLWAY13, UNS_CTRL13).

1. **Phase 0 (no training)**: s10 open-loop hold/go accuracy at uns decision frames, categories from the map tags (rebuilt by seed):
   all-way stop ('4방향 일시정지'), minor-road stop ('일시정지(부도로)'), unprotected left ('비보호 좌회전'), plus 'stopped lead car' frames.
   - Decision frames: src uns, man 0, cmd != 3, -6 < stopd < 4, |v| < 3; for the two stop-sign categories also sdone = 1 (already stopped).
     Expert label (wps_fix11): hold = plan < 0.5 m, go = plan > 1.5 m (0.5–1.5 'creep' dropped). Student: go if its plan >= 1.0 m.
     Metric = **balanced accuracy** (mean of hold-accuracy and go-accuracy), also both parts and counts.
   - Stopped lead car: any uns frame with a perceived car (v < 0.25) ahead in the ego frame (2 < x < 30 m, |y| < 1.6 m), expert plan < 0.5 m (hold) or > 1.5 m (go): same metric.
   - Train = `x11/data/c11_d0.npz` train split (episode % 20 != 0; the only s10 training file whose stop-zone labels had weight > 0; s9 drove).
     Fresh = new s10 DAgger uns episodes (400, held=False, seeds 74,000,000.., diag only) + `x12/data/c12_d0.npz` uns episodes (s10 drove; not in s10's training).
   - **Branch rule**: if all-way-stop **train** balanced accuracy >= 95 % AND fresh >= train − 3 points, the main change becomes **training length
     (3000 vs 1000 steps, same data, no feature)** instead of the feature. Otherwise the default (feature) plan below runs.

2. **Data (both arms identical)**: x9–x12 recipe files (as cyc12 'data' arm: BASE + c11_d0 + c12_d0 + c12_u0 + c12_u1) + **c13_a0**
   (new: 600 s10-DAgger uns episodes with `ALLWAY13=1` = 75 % all-way stop, ego start 6–40 m / 1.5–9 m/s, density 0.03–0.15; seeds 66,000,000..; DUAL11 labels).
   c12_d0 is the cycle-12 control DAgger file. Labels as s10: `--label_key wps_fix11 --zero_old_stop 1`, weights common_s8.sh W (w_total_cap 6, max_share 35).
   Recent (new-data) files = c12_d0, c12_u0, c12_u1, c13_a0 (recent_frac 0.5), plus c10_e0 (existing expert turnaround file) if needed for the shares below.
   **Shares pinned before training**: clo >= 26.0 % and turnaround (man) >= 9.9 %; no family > 35 %; weight products <= x6. Tuned only with
   `--src_mult` (multipliers applied before the x6 cap) and/or adding c10_e0 to the recent set, on DRY runs (shares only, no training result). Final table goes here before training.

3. **Arms** (3 training seeds each: 0, 1, 2; warm start s10; lr **2e-4**; max_steps 1000 (or the branch's lengths); same cap/threads for all; at most 2 runs at once):
   - **CONTROL** `c13c_sN`: `--stopage 1 --stopage_zero 1` (same architecture, feature fed as 0 in training and driving).
   - **FEATURE** `c13f_sN`: `--stopage 1`.

4. **Eval sets (all fresh, never used before)**:
   - GATE (selection): uns held=True 9,600,000–299 (300) + **all-way slice** uns held=False `UNS_CTRL13=allstop` 9,610,000–099 (100) = 400 uns;
     rot / obs / aly / sch held=True 9,620,000–099 (100 each); clo held=True 9,620,000–199 (200, turnaround + post-turn stop violations).
     Reference **s10 re-run on the same gate seeds** (no selection bias: s10 never saw these seeds).
   - FINAL (report + confirmation only, chooses nothing): uns held=True 950,000–499 (500) + all-way slice held=False allstop 951,000–099 (100) = 600 uns;
     rot / obs / clo / aly / sch held=True 950,000–199 (200 each). Models: expert, s9, s10, all 6 checkpoints.
   - GENERALISATION: night sets tee/skew/double (seen kinds) + yjunc/five (unseen kinds) as cyc11/12 (`gen_eval11.sh`), s10 and all 6 checkpoints.

5. **Adoption rule** (FEATURE checkpoints only; each must pass ALL, vs s10 on the gate set):
   - (A1) pooled paired at-fault (all gate episodes, all families, paired by family+seed) **lower than s10 with exact McNemar p < 0.1** (two-sided, discordant pairs);
   - (A2) post-turn stop violations (clo turnaround episodes ending 'red') <= ref + 2;
   - (A3) turnaround successes >= ref − 3;
   - (A4) every family's success (rot, uns-held, uns-allway, obs, clo, aly, sch) >= ref − 3 percentage points;
   - (A5) unseen Y/5-way (100) successes not worse beyond noise: fail if lower than s10 AND paired exact McNemar p < 0.1.
   Among passing checkpoints pick the best gate success sum (ties: fewer gate at-fault). **Confirmation on FINAL**: adopt only if its final pooled
   at-fault <= s10's and post-turn violations <= s10 + 2 and turnaround successes >= s10 − 3 (final 200 clo). Otherwise s10 stays.
   Adopted -> `data/student_s11.pt`. Else no s11.
   - Feature vs control reported separately on FINAL: pooled over the 3 seed pairs (paired by seed index + family + episode seed), exact McNemar on at-fault; arm means [range].
   - Gate results never move the final seeds; final seeds never select.

6. Old gate3 night suites (orig/pers/...) are not part of this cycle's gate (replaced by the generalisation set) — deviation from cyc12, decided here before results.

## 2026-12-10 23:36 — Phase 0 result -> branch; data and shares (before any training)
- Phase 0 (s10, balanced hold/go accuracy, `diag/cyc13_diag.md`): **all-way stop train 77.7 % [72.6–82.5]** (hold 56 %, go 99 %),
  fresh 69.6 % (new 400 eps) / 71.9 % (c12_d0). Train < 95 % -> **branch rule not met -> default FEATURE plan** (1000 steps both arms).
- c13_a0: 600 s10-DAgger eps (ALLWAY13), 114,920 samples, s10 drove: completed 86.2 %, car collision 10.3 %.
- Dry runs: base recipe gave uns 39.5 % (> 35 % -> abort), clo 16.9 %, turnaround 5.9 %. Fix (both arms identical):
  **TA_RECENT=1** (existing expert turnaround file x10/c10_e0 moved into the new-data pool, recent = c10_e0, c12_d0, c12_u0, c12_u1, c13_a0)
  + **`--src_mult uns=0.9`** (before the x6 cap).
  Final expected loss share: map 15.7 / rot 5.2 / uns 31.4 / obs 15.7 / **clo 27.0** / aly 2.7 / sch 2.3 %, **turnaround 10.3 %** (max 31.4 < 35; caps: start x man 8, total x6).
  Train samples 6,616,812; new-pool samples 545,291 (~0.47 passes in 1000 steps x 256).
- Training: 2 at a time (ctl + feat of one seed), 6 threads, 45-min cap, 1000 steps, lr 2e-4, seeds 0/1/2.

## 2026-12-11 00:46 — process only (no rule change)
- Gate results so far (c13c_s0, c13f_s0, c13c_s1): all FAIL (clo / post-turn violations / turnaround, A1 not significant). Rules unchanged.
- After training finished, finals of already-trained checkpoints started early (`pipe13_final_early.sh`, 8 procs) in parallel with the gate pipe; eval13 skips finals that already exist. Same seeds/code -> no effect on results.

## 2026-12-11 01:13 — gate results (rules unchanged)
- All 6 checkpoints GATE13 FAIL (A1 met only by c13f_s2: pooled at-fault 39->21, p=0.005; A2/A3/A4(clo) fail for all: post-turn violations 16–35 vs 0, turnaround 58–76 vs 93). See `logs/gate_table13.md`.
- Rule 5: none passes -> **s10 stays**; no student_s11.pt. Finals + generalisation still reported for all 6.
- Viewer pair = training seed 0 (c13f_s0 vs c13c_s0) as in cyc11/12 (fixed choice, not by results).
