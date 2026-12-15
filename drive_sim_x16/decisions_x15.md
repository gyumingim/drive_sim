# cyc15 decisions (written BEFORE any cyc15 training, gate or final result)

## 2026-12-11 04:48 — data H, arms, eval sets, rules

0. **Code x15** = x14 copy (code + small .pt; big data referenced from x8–x13, not copied; g14_* data discarded, not used).
   - `gen_s.py` env `PERT15=1` (class `Pert15`, clo only) + `CLO_FAR15=1` (clo seeds restricted to the 'far' variant = dead end -> turnaround -> post-turn stop approach).
     Perturbs the ROLLOUT action only on the post-turnaround stop approach (rerouted == 'turn', turn done, stop not yet made):
     *late* (p 0.5): plan x1.10–1.35 from d 7–11 m, released once d < max(3.5, v²/4 + 2) m (a 2 m/s² stop still possible) or after 2 s;
     *over* (p 0.9): creep plan 1.1–2.0 m from d 0.5–3 m (or once nearly stopped within 4 m) until the front is −0.5..+0.6 m past the line (violation only past +1.0), then released;
     *re-creep* (0–2 more, p 0.6 each): once at rest again with the stop not made, creep to +0.1..0.3 m further (cap +0.7 m).
     No *fast* approach (cyc14: 19/24 unrecoverable). Labels = fixed expert `wps_fix11` (DUAL11).
   - `eval15.py`: cyc15 gate/final seed sets (below). Everything else (sim, scoring, expert, controller, model, train_s.py) unchanged.

1. **Data H (new, fresh seeds)**: clo far-variant episodes, DAgger with two drivers:
   `h15_a` driver s10 (seeds from 69,000,000), `h15_b` driver c14f_s2 (seeds from 69,500,000). Size chosen from the smoke run so that
   overshoot-correction samples (train_s.py `overshoot_corr_clo` definition, weight>0) ≥ 3,000 in total.
   **Sanity (before training)**: expert-driven PERT15 run (EXPERT_FIX11=1, seeds 9,990,500–, 100 far eps): among approaches with a perturbation released,
   ≥ 90 % end with no stop violation. If not: fix the generator first. Smoke (diag only): s10 driver, seeds 9,990,700–.

2. **Arms** (warm start s10, F recipe = run_c14.sh ARM=F: labels wps_fix11, zero_old_stop, lr 2e-4, 1,000 steps, 6 threads, 45-min cap, ≤ 2 at once):
   - **F** control: c14f_s0 (= s11), c14f_s1, c14f_s2 reused (cyc14 weights); **one new seed F3** (same script, same src_mult).
   - **H** = F + h15_a, h15_b appended to the recent set (`--recent 8`), seeds 0–4; `--src_mult` tuned on dry runs only so family loss shares match F within ~0.2 pp (`match15.py`).
   Order: (H0,H1) (H2,F3) (H3,H4). If short of time H4 is dropped (said in RESULT).
   Share table (loss + sampling, incl. overshoot-correction and creep-label shares) printed and appended below before training.

3. **Eval sets (fresh; grep of x*–x14 scripts found none)**:
   - GATE (selection): uns held=True 9,800,000–299 + all-way slice (uns held=False, allstop) 9,810,000–099; rot/obs/aly/sch held=True 9,820,000–099; clo held=True 9,820,000–199.
     Models: s10, s11 (= F0), F1, F2, F3, H0–H4.
   - FINAL (report only, never selects): uns 970,000–499 + all-way 971,000–099; rot/obs/clo/aly/sch 970,000–199. Models (priority order): s11, adopted, H0–H4, s10, expert, F1–F3.
   - GENERALISATION (report only): night sets tee/skew/double + unseen yjunc/five (gen_eval11.sh) for s11 (reuse cyc14 json, same code/seeds) and the adopted model.
   - Paired exact McNemar (same seeds).

4. **Rules** ("post-turn violations" = clo-slice turnaround episodes ending in a stop violation, gate set):
   - ARM conditions (all must hold, else s11 stays, no checkpoint adopted):
     (R1) max over H0–H4 of post-turn violations ≤ 5;  (R2) at least 4 of 5 H seeds have ≤ 2 (if H4 dropped: all 4 ≤ 2 and R1);
     (R3) paired seeds s0–s3: sum of H violations ≤ sum of F violations (F0 = s11 re-run on the gate seeds).
   - CHECKPOINT conditions (each H checkpoint, vs s11 on the gate set):
     (C1) post-turn violations ≤ s11 + 1;  (C2) turnaround successes ≥ s11 − 2;  (C3) every family success rate (rot, uns, uns_aw, obs, clo, aly, sch) ≥ s11 − 3 pp;
     (C4) at-fault sum over all families ≤ s11 + 3.
   - Among passing H checkpoints the best gate success sum (ties: fewer at-fault) becomes **s12** → `S/drive_sim_x15/data/student_s12.pt`.
   - F3 is a control, not a candidate. Final seeds are never used for selection.

## 2026-12-11 04:53 — data H made + sanity (before any H training or gate result)
- Sanity (expert drives, EXPERT_FIX11=1, 100 far eps 9,990,500–): 55 post-turn approaches, 54 released → **0 violations (100 % recover ≥ 90 %)** → generator OK. Smoke (s10 drives, 9,990,700–): 48 released, 3 violations (student, 93.8 %).
- `h15_a` (s10, 400 far eps 69,000,000–69,000,597): 189 post-turn approaches, 182 released, 4 student violations; 83,749 samples; overshoot-corr 2,624; creep label 1,182.
- `h15_b` (c14f_s2, 400 far eps 69,500,000–69,500,607): 188 approaches, 181 released, 11 violations; 83,000 samples; overshoot-corr 2,793; creep label 1,048.
- Total overshoot-correction samples 5,417 (≥ 3,000). Events: late 213, over 338, re-creep 260. `logs/h15_stats.txt`, `data/h15_*_info.json`.
- Generalisation for s11 = cyc14 json `c14f_s0_gen11.json` copied as `data/eval_s/s11_gen11.json` (same code, same seeds); s10 likewise.
- Process: F3 training and the s10/s11 gate evals started 04:52 (rules already snapshotted 04:48); eval queue `evalq15.py` (2 workers), post chain `pipe15_post.sh`.

## 2026-12-11 04:55 — process fix (before any H training result)
- First train pipe bug: the unmatched H dry run aborts on `--max_share 35` (clo 39.7 %), so match15.py crashed; the pipe then started H0 with an empty src_mult.
  H0 was killed within 2 min (data loading only, no step result; logs kept as `logs/killed_c15h_s0_nomult_*.txt`). match15.py now reads the shares printed before the abort.
  Restarted as `pipe15_train2.sh` (match -> share table -> H0..H4 in 2 slots). F3 (started 04:52) unaffected.

## 2026-12-11 04:57 — share table (dry runs, BEFORE any H training; F3 training already started with the unchanged cyc14 F recipe)
| arm | train samples | map | rot | uns | obs | clo | aly | sch | turn-around (man) | overshoot_corr_clo draw/loss (n) | overshoot_corr_uns+clo draw/loss (n) | creep_label_uns+clo draw/loss (n) | hold_label_uns+clo draw/loss (n) | stop_done_go draw/loss (n) | h15_a+h15_b draw/loss | c11_d0 draw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F (target, c14 F src_mult) | 6616812 | 15.7 | 5.2 | 31.5 | 15.8 | 26.8 | 2.7 | 2.3 | 9.7 | 0.0235 / 0.0179 (284) | 0.2345 / 0.1713 (2828) | 0.7129 / 0.52 (8598) | 1.4492 / 1.0571 (17479) | 4.9467 / 4.6181 (120976) | 0 / 0 | 12.707 |
| H (src_mult rot=0.9469,uns=1.2189,obs=0.9490,clo=0.6122,aly=0.9972,sch=0.9350) | 6775625 | 15.7 | 5.2 | 31.5 | 15.8 | 26.8 | 2.7 | 2.3 | 11.0 | 0.3739 / 0.1605 (5439) | 0.5487 / 0.31 (7983) | 0.7343 / 0.5494 (10683) | 1.7735 / 1.2374 (25802) | 4.9651 / 4.6451 (132407) | 10.916 / 12.225 | 10.534 |
- matching: 3 dry iterations, max family error 0.0 pp (logs/match15_H.json).

## 2026-12-11 06:20 — gate result (rules unchanged)
- Post-turn violations on the gate clo slice: H s0–s4 = 0/0/0/0/0; F s0 (= s11)/s1/s2/s3 = 3/10/22/13; s10 0. Turnaround ok H 104–105/105, F 80–101, s10 104.
- Arm R1 (max 0 ≤ 5) ok, R2 (5/5 ≤ 2) ok, R3 (paired s0–s3: H 0 ≤ F 48) ok → ARM PASS.
- Checkpoints: H0 fail C3 (obs 84 vs s11 90, −6 pp), H2 fail C4 (at-fault 30 > 23 + 3); H1, H3, H4 PASS. Best gate sum: H4 920 (H1 917, H3 917)
  → **adopt c15h_s4 → data/student_s12.pt**. Finals report only.
