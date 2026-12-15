# r2 decisions (fix r1b's obstacle timeouts with data; keep r1b's gains)

## 2026-12-11 14:11 — written BEFORE any r2 training or r2 EVAL-R1 result
0. **Code** drive_sim_r2 = drive_sim_r1 copy. Changes: `gen_s.py` (+ env STUCK_CUT: end a data episode after N consecutive still steps),
   `r1data.py` (+ bucket `obs/dag`, + `R2_FILES`), `train_r1_gpu.py` (+ `--r2_files`, `--tables_only`), new `make_shares_r2.py`, `diag_*.py`,
   `obs_subscenes.py`, `table_r2.py`, `evalq_r2.py`, `pipe_r2.sh`. Sim, scoring, expert, controller, model, tokens, EVAL-R1 (`evalr1.py`) unchanged.
1. **Diagnosis** (`diag/r2_diag.md`, fresh diag seeds 1.51e9 / 1.511e9 — not EVAL-R1): r1b's obstacle timeouts are mostly a mutual-yield
   DEADLOCK at the borrow-zone entry (77/89; the expert and s12 fall into the same deadlock, less often: 9 and 10 vs 19/36/34 of 160 obs_h);
   the rest (10/89) are missed gaps (expert label 'go', student holds). Within-obstacle scene shares are the same as s12's; the big difference is
   that s12 drew 46 % of its obstacle samples from the latest student-driven DAgger (c11_d0, c12_d0), r1b 7 %, and no data from r1b's own states.
   The sim/expert deadlock itself is NOT fixed (EVAL-R1 must stay fixed); reported as a bug.
2. **New data** `data/r2o_d{0,1,2}.npz`: obstacle-only DAgger, driver r1b_s{0,1,2} (one file each), expert labels (DUAL11 → wps_fix11 stored),
   400 episodes each, seeds 91,000,000 / 91,100,000 / 91,200,000 (+0..399; never used before: data seeds ≤ ~74.0 M, EVAL-R1 ≥ 1.0e9, diag 1.51e9),
   training-range layouts only (held=False: lw 2.9–3.8, parked/double/broken/work, zone 8–34 m excl. 24–28, straight 40 % / R 100–600 excl. 130–150),
   every 2nd step, STUCK_CUT=100 (episode ends after 10 s standing still: no flood of identical deadlock 'hold' samples). Same s12 sample weights.
3. **Recipe r2** (`logs/shares_r2.json`): r1b recipe unchanged (files, labels, weights, loss_mult, floors, loss, lr 7e-4 OneCycle, batch 512,
   augmentation, 32,000 steps, GPU path, sleep 9 ms/step) EXCEPT the obstacle family's 7.5 % of every batch is split into
   `obs/other` 4.0 % + **`obs/dag` 3.5 %** (floor; ≈ s12's 46 % recent-DAgger concentration inside obstacles). Every other bucket/family share and floor = r1b.
   Mixed variables vs r1b (all in the obstacle family): new data + a different within-obstacle mix (old obstacle files drawn 4.0 % instead of 7.5 %).
   Small side effect: the fixed val set is redrawn with the new buckets (same rng), so val numbers are not exactly comparable to r1b's.
   Tables (draw and expected loss share per bucket/family; abort if any family loss > 35 % or any weight > 6) printed from the loaded data
   before training → `logs/tables_r2.json`, `logs/tables_r2.txt`.
4. **Arm r2**: from scratch, 32,000 steps, **training seeds 3, 4, 5** (new; avoids r1b seed 0's selection bias). One training at a time on the GPU,
   GPU ≤ ~70 % (9 ms sleep per step), checkpoint (model+optimizer+scheduler+RNG) every 500 steps, resumable (`bash pipe_r2.sh`).
5. **Decision rule** (same as r1/r1b, FULL EVAL-R1, 4,750 episodes, vs s12 `drive_sim_x15/data/student_s12.pt`):
   (D1) r2 3-seed mean success ≥ s12 − 2 pp on EVERY family; (D2) r2 3-seed mean total at-fault rate ≤ s12's;
   (D3) seed range of post-turn violations ≤ 2. If all pass, the best r2 seed by EVAL-R1 summary score (ties → fewer at-fault) →
   `drive_sim_r2/data/student_r2.pt` = new official baseline. Otherwise s12 stays official.
   Reported, not used in the rule: paired exact McNemar per family (failures, at-fault) vs s12 AND vs r1b (r2_sK vs r1b_s(K-3), same EVAL-R1 seeds).
6. Eval: existing EVAL-R1 jsons of s12, expert, r1b_s0..2 are reused (copied from drive_sim_r1, not re-run); the queue skips existing jsons.
