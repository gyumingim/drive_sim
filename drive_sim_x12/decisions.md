# cyc12 decisions (written before any cyc12 training / gate / final result)

## 2026-12-10 21:20 — cause, arms, data, gate, adoption rule
Written after the Phase-1 diagnosis (diag seeds 72M only, `diag/cyc12_diag.md`), BEFORE any cyc12 training, gate or 940000.. run.

0. **Cause**: no sim / scoring / expert bug (teacher takeover at the first hold-vs-go disagreement: 0 at-fault in 30 cases, re-simulation exact;
   expert alone 1 at-fault / 500). s10 at-fault uns = student entry judgment: launches into a too-small gap / not its turn (13/24 held-shape,
   14/20 training-range, incl. all-way-stop turn order), drives into a car standing in the box / a queued lead car on the priority road (6/24),
   no-yield 2, creep 1. Training-range rate ~ held-shape rate (5 % vs 4.8 %) -> not only a distribution shift. s10 ~ s9 on the same 500 seeds (24 vs 23).
1. **Code x12** = x11 + `scen.UNS_WIDE12` (env, default OFF; training-only, held maps byte-identical, 100 seeds checked) + `SWorld._spawn` NPC
   desired speed x `mp.vd_scale` (default 1.0 -> identical) + `gen_s` info field + `diag/` + `gate_c12.py` + `run_c12.sh`. Evaluation code paths unchanged.
2. **Warm start = s10** (`data/student_s10.pt`) for every run. Labels as s10: `--label_key wps_fix11 --zero_old_stop 1`. Weights common_s8.sh W unchanged.
   No new parameters (nothing to zero-init). lr 4e-4, max 1000 steps, **60-min cap (same for all 6 runs, run concurrently, 2 threads each)**; actual steps reported.
3. **Data** (all DUAL11 labels, new seeds):
   - `c12_d0` (both arms): DAgger s10, 1000 eps, s8 family mix, map_frac 0.15, seeds 63,000,000.. (already generated, 161,640 samples).
   - `c12_u0` (data arm only): DAgger s10, 800 eps, uns only with UNS_WIDE12, seeds 64,000,000..
   - `c12_u1` (data arm only): expert (DART levels 0/0.5/1.0), 400 eps, uns only with UNS_WIDE12, seeds 65,000,000..
4. **Arms** (3 training seeds each: 0, 1, 2; same data files across seeds -> data-sampling variance not in the spread):
   - **ctl** (`c12c_sN`): s9/s10 recipe files + c11_d0 + c12_d0; recent = last 2 (c11_d0, c12_d0), recent_frac 0.5.
   - **data** (`c12d_sN`): ctl files + c12_u0 + c12_u1; recent = last 4, recent_frac 0.5. Mixed variables: more episodes (+1,200) AND more uns content
     AND wider uns geometry/traffic. (cyc11 'scale' arm = 3x generic data did not change uns -> 'just more data' is partly controlled, 추정.)
   - Dry-run loss-share table printed first (`logs/c12*_dry.txt`); abort if any family > 35 % (train_s --max_share 35); weight product cap x6 (w_total_cap 6).
     If the data arm aborts on the share rule, c12_u0/u1 are subsampled by episode (fixed rng) until it passes — recorded here before training.
   - No optional third arm.
5. **Gate** (`gate_c12.py`) = gate3 rules unchanged with **target uns**, vs **s10_ref12** (s10 re-run with x12 code on dev 900050..099, uns 900000..049,
   clo ext 905000..149), plus G1 uns at-fault (100 uns gate seeds) <= ref, G2 turnaround successes >= ref − 3, G3 post-turn stop violations <= ref + 2
   (200 clo gate eps). Night fixed suites only for scen-part passers; night reference as cyc11 (x10 c10c_s1 file; absolute thresholds).
6. **Adoption**: among GATE12 PASS candidates adopt the highest dev success total (rot+uns(100)+obs+clo(200)+aly+sch); ties -> fewer uns at-fault (gate).
   None passes -> s10 stays the official baseline; the best is reported as provisional.
7. **Effect claims** (final 940000..199 only): "data arm reduces uns at-fault vs control" only if the arm mean is lower AND >= 2 of 3 seeds are lower
   than the paired control seed; else "not shown". Same rule for post-turn car collisions and turnaround success. Paired McNemar per checkpoint
   vs paired control and vs s10, no correction -> 추정.
8. **Final**: 940000..199 (200/family, never used) for expert, s9, s10 and all 6 checkpoints. **Generalisation**: gen11 sets (seen tee/skew/double 200000..,
   unseen yjunc/five 400000..) for s10 and the 6 checkpoints (s9 / s2 from x11 reused, same code path). Final seeds choose nothing.
9. **Compute order**: s10_ref12 gate + reference finals (expert, s9, s10) run during training (4 procs); gate then finals for the 6 checkpoints.

## 2026-12-10 21:29 — data sizes and dry-run shares (before training starts; no result known)
- c12_d0 161,640 samples (1000 eps); c12_u0 149,266 (800 uns-wide DAgger eps; s10 drove: completed 84.5 %, car collision 5.8 %); c12_u1 75,332 (400 uns-wide expert eps; completed 90.8 %, car collision 0.5 %).
- Dry-run expected loss share: ctl map 19.3 / rot 7.8 / uns 12.2 / obs 26.9 / clo 26.3 / aly 4.0 / sch 3.5 %; data map 17.5 / rot 6.5 / uns 28.0 / obs 21.0 / clo 20.8 / aly 3.3 / sch 2.9 %.
  Max 28.0 % < 35 % -> no subsampling. Train samples ctl 6,296,048 / data 6,507,736; new (recent) samples 308,098 / 519,786.
- Mixed variable made explicit: the data arm gives the uns family ~2.3x the loss share (12 -> 28 %) and the other families ~20 % less.

## 2026-12-10 21:32 — process change (no training / gate / final result known)
- 6 concurrent runs exhausted RAM (63 GB; each run ~18–23 GB) -> all 6 killed within 2 min (still loading; logs in `logs/killed_2129/`).
  Restart: rounds of 2 (paired ctl + data of the same seed), **6 threads each, 40-min cap**, max 1000 steps — identical for all 6 runs. Reference evals keep 4 procs.

## 2026-12-10 22:05 — observation after 2 gate results (c12c_s0, c12d_s0 both FAIL); rules NOT changed
- s10 (= c11f_s1) was chosen in cyc11 as the best dev total among 6 checkpoints on THESE gate seeds (and s10_ref12 reproduces it 500/500).
  The gate reference is therefore optimistically biased (selection on the same seeds, 'winner's curse'); any new checkpoint will tend to look worse.
  The pre-written rule stays as is for this cycle; this bias is reported, and cycle 13 should use fresh gate seeds for the reference.

## 2026-12-10 22:38 — gate results (appended after the gate; rules unchanged)
- All 6 checkpoints GATE12 FAIL at the scen part (night suites not run): c12c_s0 (uns −4, uns fault 9>5, turnaround 76<90), c12c_s1 (uns 83 not > 84),
  c12c_s2 (uns −3, uns fault 8, clo fault 3), c12d_s0 (uns −1, fault 7, turnaround 85, post-turn viol 7), c12d_s1 (uns +3 but turnaround 72, post-turn viol 21),
  c12d_s2 (uns −3, turnaround 83, post-turn viol 11).
- Rule 6: none passes -> **s10 stays the official baseline**; no student_s11.pt. Finals 940000 + generalisation still run for all 6 (report only).
