# r1 decisions (methodology reset: from-scratch training on all data with fixed shares)

## 2026-12-11 09:04 — written BEFORE any r1 training, sanity run or EVAL-R1 result

0. **Code** drive_sim_r1 = x15 copy (sim, scoring, expert, controller, model, tokens unchanged). New: `r1data.py` (explicit per-file flags,
   weights, scene tags), `inventory.py`, `s12_emul.py`, `make_shares.py`, `train_r1.py` (bucket sampler, from scratch), `evalr1.py` (EVAL-R1).
   Big data referenced in place (x..x15), not copied. Official baseline s12 = x15/data/student_s12.pt (copied, sha256 f26f2b38…).

1. **Data** (details `data_inventory.md`): 41 files, 7.36 M train samples with weight > 0. All x..x15 scenario-era files incl. 8 never used by s12
   (s5_d2, s6_d3, s7s0_d1/d2, s8s1_d1, c11_x1, c11_x2, p0_fresh). Excluded: g14_* (judged unhelpful in cyc14), pre-scenario gen_g files
   (drive_sim/data r3_*, train*, n1*_d3), x16 (aborted). Labels: `wps_fix11` where present, else `wps` with old stop-zone samples weight 0
   (zero_old_stop) and the s12 file rules made explicit per file (stale obs for r4/s1/s2, old turn-around for r4/s1/s2/s3, ambiguous stop
   zone for files without sdone, man cap 150/episode, weight product cap x6).

2. **Fixed share sampler** (`logs/shares_r1.json`): every batch of 512 is drawn by multinomial over 13 (family, scene-tag) buckets, uniform
   inside a bucket; file order and file recency play no role (`--recent` not used).
   Family draw targets = s12 effective draw shares (emulated from its sampler, `logs/s12_emul.json`; the emulation reproduces the logged
   s12 loss shares to 0.1 pp), rounded:
   | family | map | rot | uns | obs | clo | aly | sch |
   |---|---|---|---|---|---|---|---|
   | draw % | 21 | 7 | 32 | 7.5 | 25 | 4 | 3.5 |
   **Floors** (% of every batch; a bucket below its floor is raised to it, the excess comes from the same family's 'other'):
   | bucket | definition | floor % | s12 effective % | natural % |
   |---|---|---|---|---|
   | clo/ovs + uns/ovs | overshoot-then-stop correction: stop zone, sdone 0, −1.5 < stopd < 0.6, plan < 0.5 m (fix11 labels: c11_d0, H, c12_*, c13) | 0.35 + 0.15 | 0.37 + 0.18 | 0.07 + 0.04 |
   | clo/postturn | post-turnaround stop approach: clo, after a turn-around sample in the episode, man 0, −1.5 < stopd < 20, sdone 0 | 1.5 | 1.57 | 0.64 |
   | clo/turn | turn-around manoeuvre (man > 0 or cmd = turn-around) | 7.0 | 7.31 | 4.12 |
   | uns/aw | all-way stop decisions: uns episode whose map is all-way stop (from the seed), −1.5 < stopd < 3, \|v\| < 1.5 | 2.5 | 2.73 | 1.05 |
   | uns/launch | unsignalized launch decisions (other uns maps), same zone | 1.5 | 1.56 | 0.61 |
   Loss: s12 recipe (L1 × weight + 0.2 × 8-class phase CE × weight). Fixed family loss multipliers = s12 src_mult (rot .947, uns 1.219,
   obs .949, clo .612, aly .997, sch .935), applied before the x6 cap → expected loss shares map 15.6 / rot 5.6 / uns 31.8 / obs 15.7 /
   clo 26.1 / aly 2.9 / sch 2.3 % (max 31.8 < 35; s12 15.7/5.2/31.5/15.8/26.8/2.7/2.3). Max weight product 6. Table `logs/loss_table_r1.txt`.
   `train_r1.py` reprints both tables from the loaded data and aborts if any family > 35 % or any weight > 6.

3. **Training**: random init, architecture = s12 (student_s.CFG d 64, 3 layers, nav, sdone, aux 8; 142 k params). AdamW lr 7e-4 OneCycle
   (5 % warm-up), batch 512, wd 1e-4, augmentation as train_s (noise .2, drop .05, speed noise .3), **6,000 steps** (3.1 M draws ≈ 0.4 epoch;
   s12's lineage totalled ~30 k fine-tune steps; s1 from r4 used 6,000 steps at lr 7e-4). Measured speed ≈ 120 steps/min alone (6 threads).
   Val every 500 steps on a fixed 20 k val set (episode % 20 = 0, drawn with the same bucket shares); s12 evaluated once on the same val set.
   Plateau check: val loss improvement over the last 1,000 steps < 1 % of its value (reported either way).
   Seeds 0, 1 in parallel (6 threads each), then seed 2. **Sanity first**: one 1,000-step run on all data must reach a val loss clearly
   below the 100-step value and drive 42 episodes (6 per family + 6 map) without obvious breakage (moves, completes most aly/sch).

4. **Decision rule (EVAL-R1, written before results)**: the from-scratch recipe replaces the warm-start lineage only if ALL hold:
   (D1) its 3-seed mean success is ≥ s12 − 2 pp on EVERY EVAL-R1 family;
   (D2) its 3-seed mean total at-fault rate ≤ s12's;
   (D3) stability: seed range (max − min) of post-turn violations ≤ 2.
   If it passes, the best seed by EVAL-R1 summary score (mean success over families; ties → fewer at-fault) → `data/student_r1.pt`.
   Otherwise s12 stays official and the gap + likely cause are reported. Paired McNemar (exact) vs s12 per family is reported, not used in the rule.

## 2026-12-11 09:12 — sanity results + step count (BEFORE the full runs; no EVAL-R1 result of any r1 seed exists)
- Sanity run (`data/sanity.pt`, seed 99, all data, 1,000 steps, 12 threads, 6.7 min ≈ 150 steps/min): val loss 1.212 (step 100) → 0.786 → 0.541 → 0.471 → **0.447** (step 1,000);
  s12 on the same val set 0.246. Tables printed from the loaded data agree with `logs/loss_table_r1.txt` (max family loss 31.8 %; turn-around loss share 9.1 % vs s12 11.0 %).
- Driving check (95 EVAL-R1-smoke episodes, `--frac 0.02`, same seeds as the s12 throughput smoke): moves and finishes (clo 10/12, sch 9/10, aly 7/10, obs 7/12 ok;
  rot 0/10 = off-route, uns 2/21) → no pipeline breakage; clearly under-trained, as expected at 1,000 steps.
- Because val loss is still far from s12 at 1,000 steps, the full runs use **8,000 steps** (not 6,000; 4.1 M draws ≈ 0.56 epoch), lr 7e-4 OneCycle, 6 threads each,
  seeds 0+1 in parallel, seed 2 when the first ends. Time budget sets the ceiling (≈ 85 min per run).
- EVAL-R1 defined in `EVAL_R1.md` (09:13), 4,750 episodes/model, ≈ 13.6 k CPU-s per student.

## 2026-12-11 10:00 — DEVIATION (user request, before any r1 result): CPU training stopped, restarted from scratch on the GPU
- Why: CPU-bound (≈75 steps/min with 2 runs, worse with evals; 8,000 steps ≈ 1h45 per seed). GPU (RTX 5080) was idle.
- Stopped r1_s0 / r1_s1 (CPU path) at ≈ step 2,000 (val loss 0.406 / 0.395). Logs kept in `logs/killed_cpu/`; NOT results, not used for anything.
  Both restarted **from scratch** (no resume; the sampler implementation changed).
- New path `train_r1_gpu.py` (Python312, torch 2.11+cu128): all train arrays + the fixed val set on the GPU (cars/peds/objects ragged, ego-relative float16;
  route mask bit-packed; 3.56 GB), bucket sampling with torch.multinomial + uniform index, tokens built on the GPU. **Recipe unchanged**: same files, labels,
  weights, loss_mult, shares/floors, loss, OneCycle lr 7e-4, batch 512, augmentation, 8,000 steps, same val set (same rng).
- Equivalence check: GPU vs CPU tokens on 512 samples, same random-init net → max plan difference 0.003 m (mean |plan| 2.4 m); pads identical.
  200-step runs (seed 0): val loss step 100 CPU 1.160 / GPU 1.149 step 200 CPU 1.058 / GPU 1.045 (ADE 1.665 / 1.660).
- Speed ≈ 24.8 steps/s (≈ 5.5 min per 8,000 steps), GPU utilisation ≈ 30 % → no sleep needed (limit 70 %). One training at a time.
- Crash safety: model + optimizer + scheduler + RNG saved every 500 steps (`data/r1_sN.pt.ckpt`); `pipe_train_gpu.sh` skips finished seeds and resumes partial ones;
  the eval queue skips existing jsons. Resume command: `cd drive_sim_r1 && bash pipe_train_gpu.sh; bash pipe_post.sh`.
- Eval queue restarted with 6 procs/worker (CPU freed); the partial s12/expert evals at 2 procs were discarded (no json written).

## 2026-12-11 11:24 — after the EVAL-R1 result (rule FAILED, s12 stays): one DIAGNOSTIC run (not a candidate)
- Result: r1 fails D1/D2/D3 (`logs/table_r1.md`). Main loss = stop/red violations on uns and signal maps; offline val ADE for map/other 0.40 vs s12 0.24, rot 0.95–1.0 vs 0.82,
  while uns buckets are offline *better* than s12 → hypothesis: under-training (8,000 steps = 0.56 epoch; map 0.29 passes; val loss still −1.0…1.3 % over the last 1,000 steps).
- Diagnostic: same recipe, seed 0, **32,000 steps** (4×) on the GPU (`data/diag_long_s0.pt`), evaluated on EVAL-R1 with `--frac 0.2` (first 20 % of every slice, 950 episodes)
  together with s12 and r1_s0 on the same subset (reused from their full jsons). Report only; it cannot change the decision (rule already applied).

## 2026-12-11 11:43 — diagnostic result + NEW ARM r1b (written before any r1b full-suite result)
- Diagnostic (seed 0, 32,000 steps, val loss 0.175 vs s12 0.246) on the 20 % EVAL-R1 subset (950 eps): mean success 93.2 vs s12 92.3 / r1(8k) 78–81;
  at-fault 20 vs s12 38; stop/red violations 1 (r1 8k: 108–126). → the 8,000-step failure was mainly UNDER-TRAINING (`logs/diag_cmp.md`).
- **r1b** = identical recipe with **32,000 steps** (the convergence requirement of STEP C was not met at 8,000). Seeds 0, 1, 2:
  seed 0 = the diagnostic run itself (`data/diag_long_s0.pt`, same recipe/seed; resumed once at step 12,000 from its full checkpoint incl. RNG, sleep 9 ms/step added to keep GPU ≤ 70 %),
  seeds 1, 2 trained fresh (GPU, one at a time, sleep 9 ms/step).
- Same decision rule (section 4, D1–D3 vs s12 on the FULL EVAL-R1); if it passes, best r1b seed by summary score → `data/student_r1.pt`.
- Caveat (selection): the decision to run r1b was made after seeing seed 0 on 20 % of the EVAL-R1 seeds; seeds 1, 2 are untouched by that.

## 12:58 r1b 결과
- D1 실패 (장애물 -5.9 pp, 시간 초과), D2·D3 통과 → 불통과, s12 유지. student_r1.pt 없음.
