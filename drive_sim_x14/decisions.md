# cyc14 decisions (written BEFORE any cyc14 training, gate or final result)

## 2026-12-11 02:00 — arms, data, shares, eval sets, adoption rule

0. **Code x14** = x13 copy (+ data referenced from x9–x13, not copied) with two additions:
   - `gen_s.py` env `PERT14=1`: DART-style stop-line perturbations of the ROLLOUT action only (class `Pert`): per stop-sign approach
     (drive mode, stop not yet made) 15 % none / 40 % *over* (creep plan 1.1–2.2 m from 1–4 m before the line or once nearly stopped, until the
     front is −0.6..+0.8 m past the line; violation only past +1.0) / 15 % *fast* (policy plan ×1.3–1.8 from 6–14 m until 4 m) /
     15 % *under* (zero plan 1–3 s from 2.5–6 m) / 15 % *lat* (one lateral jump 0.2–0.5 m, yaw ±0.08). Labels = fixed expert (`wps_fix11`, DUAL11).
   - `train_s.py`: prints sampling ('draw', weight>0) and loss shares of stop-line subsets (overshoot-correction, creep labels, hold labels,
     stop-done-go) and per file (log only; training math unchanged).
   Sim / scoring / expert / controller / model unchanged (s10 architecture for every arm: no stopage feature).

1. **Data G (new)**: s10 DAgger + PERT14, fresh seeds: `g14_c` clo 360 eps (67,000,000–359; 112 post-turn stop approaches), `g14_u` uns 120 (67,100,000–119),
   `g14_a` uns ALLWAY13 120 (67,200,000–119) = 600 eps, 101,136 samples. Smoke seeds 9,990,300–323 / 9,990,400–423 (diag only).
   Note: *fast* on clo post-turn approaches mostly ends in a roll-through (19/24 eps; unrecoverable at release) — kept (expert label = brake/hold).

2. **Arms** (warm start s10, labels `--label_key wps_fix11 --zero_old_stop 1`, weights common_s8.sh W, 1000 steps, 6 threads, 45-min cap, 2 runs at once):
   - **R** (1 seed, s0): exact cyc12 control recipe (run_c12.sh ARM=ctl): recent 2 = c11_d0, c12_d0; **lr 4e-4** (as cyc12; not 2e-4); no src_mult.
     Shares = cyc12 control exactly (map 19.3 / rot 7.8 / uns 12.2 / obs 26.9 / clo 26.3 / aly 4.0 / sch 3.5, man 9.9).
     Sanity rule: R post-turn violations on the gate clo slice (9,720,000–199) ≤ 2 expected. If > 6 (badly broken): stop and investigate the environment before reading other arms.
   - **B** (seeds 0,1,2): cyc13 control recipe minus the feature: TA_RECENT order, recent 5 = c10_e0, c12_d0, c12_u0, c12_u1, c13_a0; `--src_mult uns=0.9`; lr 2e-4.
   - **F** (seeds 0,1,2): B + c11_d0 moved into the recent set (same file list/order, `--recent 6`); `--src_mult rot=0.9265,uns=1.0962,obs=0.9018,clo=1.1460,aly=0.9619,sch=0.9083` (dry-run matched to B, logs/match14_F.json).
   - **G** (seeds 0,1,2; 2 if short of time, see 5): B + g14_c, g14_u, g14_a appended to the recent set (`--recent 8`); `--src_mult rot=1.0148,uns=0.8998,obs=1.0958,clo=0.8063,aly=1.0311,sch=0.9981` (logs/match14_G.json).
   Training order (pairs): (R0,B0) (F0,G0) (B1,F1) (G1,B2) (F2,G2). If (F2,G2) cannot start by 04:05, G2 is dropped (G = 2 seeds) and F2 runs alone.

3. **Share table (dry runs, before training)** — loss share % by family; draw/loss % of stop-line subsets (train split, weight>0):
| arm | map | rot | uns | obs | clo | aly | sch | turnaround | overshoot-corr clo draw/loss | overshoot uns+clo | creep label | hold label | stop-done-go | c11_d0 draw | new G files draw/loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 19.3 | 7.8 | 12.2 | 26.9 | 26.3 | 4.0 | 3.5 | 9.9 | 0.0507 / 0.0321 (n 284) | 0.2189 / 0.1388 | 0.3067 / 0.1945 | 0.7563 / 0.4796 | 2.7524 / 2.2492 | 27.34 | - |
| B | 15.7 | 5.2 | 31.4 | 15.7 | 27.0 | 2.7 | 2.3 | 10.3 | 0.0032 / 0.0023 (n 284) | 0.1862 / 0.1186 | 0.8308 / 0.5312 | 1.5116 / 0.9641 | 5.5185 / 4.5383 | 1.21 | - |
| F | 15.7 | 5.2 | 31.5 | 15.8 | 26.8 | 2.7 | 2.3 | 9.7 | 0.0235 / 0.0179 (n 284) | 0.2345 / 0.1713 | 0.7129 / 0.5200 | 1.4492 / 1.0571 | 4.9467 / 4.6181 | 12.71 | - |
| G | 15.7 | 5.2 | 31.5 | 15.5 | 27.1 | 2.7 | 2.3 | 10.5 | 0.0668 / 0.0395 (n 998) | 0.3107 / 0.2002 | 0.8948 / 0.5834 | 1.6275 / 1.0625 | 5.5501 / 4.5799 | 1.20 | 8.67 / 9.65 |
   - F vs B differ only in c11_d0's sampling (1.2 → 12.7 % draw) plus src_mult re-balancing; side effects recorded above (turnaround share 10.3 → 9.7 %, creep/stop-done-go draw slightly lower).
   - G vs B: + 600 new eps (8.7 % draw / 9.6 % loss), family shares matched within 0.2 pp; turnaround 10.5 %.

4. **Eval sets (fresh, never used before; grep of all scripts found none)**:
   - GATE (selection; s10 re-run on the same seeds): uns held=True 9,700,000–299 (300) + all-way slice uns held=False UNS_CTRL13=allstop 9,710,000–099 (100);
     rot/obs/aly/sch held=True 9,720,000–099 (100 each); clo held=True 9,720,000–199 (200). Run for s10, F×3, G×n. (R: clo slice only = sanity check. B: not gated, not a candidate.)
   - FINAL (report only, never selects): uns held=True 960,000–499 (500) + all-way slice 961,000–099 (100) = 600 uns; rot/obs/clo/aly/sch held=True 960,000–199 (200 each).
     Models: expert, s9, s10, R, B×3, F×3, G×n. Paired exact McNemar (by family + seed).
   - GENERALISATION: night sets tee/skew/double (seen) + yjunc/five (unseen), as cyc11–13 (\`gen_eval11.sh\`), s10 + every checkpoint (report only).

5. **Adoption rule** (candidates = F and G checkpoints; vs s10 on the GATE set):
   - (A1) post-turn stop violations ≤ s10 + 2;  (A2) turnaround successes ≥ s10 − 3;
   - (A3) every family's success rate (rot, uns, uns_aw, obs, clo, aly, sch) ≥ s10 − 3 percentage points;
   - (A4) at-fault: **arm-level** pooled over the arm's checkpoints (each paired with s10 on the same seed; s10 rows reused per checkpoint), exact two-sided McNemar on
     discordant at-fault pairs: all-way slice (uns_aw) at-fault lower than s10 with p < 0.1, **or** unsignalized (uns + uns_aw) at-fault lower with p < 0.1;
     and the checkpoint's own at-fault on that slice ≤ s10's.
   - Among passing checkpoints pick the best gate success sum (ties: fewer gate at-fault). Adopted → \`data/student_s11.pt\`. Else s10 stays.
   - **"Cause confirmed"** only if F has fewer post-turn violations than B for all 3 seed pairs (seed i vs seed i) on the FINAL clo slice (B is not gated).
   - Final seeds are never used for selection. No final veto (deviation from cyc13: the user's cycle-14 rule set has none).

## 2026-12-11 02:03 — process change (before any training or gate result)
- Compute projection (≈1,650 eval proc-minutes needed vs ≈1,580 available before 05:20) → **G = 2 seeds (G0, G1)** decided now; round 5 = F2 alone.
  The first train pipe was restarted (R0 already running since 02:01:12, untouched); B0 started 02:02:44 instead of 02:01:57 (a duplicate B0 from the old pipe was killed within 2 min, before any step result; its log kept as logs/killed_c14b_s0_train_dup.txt).

## 2026-12-11 02:05 — viewer and tables (before any result)
- Viewer cyc14 (final seeds): clo turnaround episodes (post-turn stop) + all-way slice; drivers = adopted (if any) else F s0, plus G s0, B s0, s10, expert (training seed 0 = fixed choice).
  Episodes where any driver has at-fault or a stop violation first, then all-ok ones (8 per slice).
- Tables: `gate14.py` (gate + adoption), `final_table14.py` (final, arm mean [range], F/G vs B per seed, pooled McNemar), `gen_table14.py`.

## 2026-12-11 02:21 — process only (no rule change)
- R0 trained = c12c_s0 bit-for-bit (max weight diff 0.0). R sanity (gate clo slice): post-turn violations 0 (≤ 2 → environment OK), turnaround 78/100 (21 timeouts; c12c_s0 was also weak on turnaround).
- s10 gate done. Idle cores during training: finals of s10/expert/s9/R0/B0 started early (`pipe14_early.sh`, 4 procs). Same code/seeds → no effect.
- 03:25 process: the final pipe started a duplicate R0 final while pipe14_early was running it; the duplicate was killed after 1 min (R0 final json comes from the early run; logs/eval_c14r_s0_final.txt was truncated by the duplicate, log only).
- 03:41 process: pipe14_final.sh replaced by pipe14_final2.sh (2 parallel workers with per-model lock) to use idle cores; the running B0 final continues (procs_final=3 kept until it ends).

## 2026-12-11 04:20 — gate result (rules unchanged)
- gate14: only **c14f_s0 PASS** (A1 viol 1 ≤ 2, A2 turnaround 99 ≥ 96, A3 all families, A4 F-arm all-way at-fault 15→7 pooled, 4/12 p=0.077, own 1 ≤ 5). gate sum 923 (s10 911).
  F1 (viol 5), F2 (viol 16), G0 (26), G1 (13) fail. → rule 5: **adopt c14f_s0 → data/student_s11.pt**. Finals report only.
- 04:43 final + independent check done; RESULT.md written. s11 = c14f_s0.
