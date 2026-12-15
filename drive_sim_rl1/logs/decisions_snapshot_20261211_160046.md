# rl1 decisions (RL fine-tune of r2 for intersections, with a DAgger/BC control arm)

## 2026-12-11 16:00 — written BEFORE any RL / control training and before any rl1 EVAL-R1 result
0. **Code** drive_sim_rl1 = drive_sim_r2 copy. Sim, scoring, expert, controller, tokens, EVAL-R1 (`evalr1.py`) unchanged.
   Changes: `model.load_student` (+ optional `rl_state` -> RL head), `student_s.plan_s` (+ RL head path, deterministic mean), new `rl_head.py`,
   `rl.py`, `rl_gpu.py`, `train_rl.py`, `sanity_rl.py`, `gen_ctl.py`, `train_ctl` (= `train_r1_gpu.py` + `--init`, `--ctl`), queue/table scripts.
   Baseline = official r2 = `drive_sim_r2/data/student_r2.pt` (= r2_s4, sha256 db5176…); its EVAL-R1 json is reused (copied, not re-run).
1. **Action distribution (RL arm)**: r2 network FROZEN (its plan is the base action). New head on the frozen ego-summary feature
   (plan head's LayerNorm output, 64) + v, plan length, first-waypoint distance -> 1-D Gaussian **speed offset u (m/s)**, std learned (start 0.3,
   clamp 0.08–0.5), mean layer zero-init (start policy == r2, checked bit-identical on 3 episodes). u re-times r2's waypoints along r2's own
   polyline (target arc length L_i + u t_i, >= 0; route centreline if r2 holds); decided every 4 sim steps (0.4 s), clipped ±3 m/s.
   Only in normal driving (not during turn-around manoeuvres). Eval uses the mean (deterministic). Value head on the same features + time fraction.
2. **Reward** (per step): +0.02 / m route progress; −4 at each stop-sign / red-light violation; jerk −0.001·min(|jerk|,30)·dt.
   Terminal: ok +3, at-fault collision −8, non-fault collision 0, off-route −4, timeout −2.
3. **PPO**: 48 episodes / iteration, 40 iterations (1,920 training episodes per seed), GAE γ 0.99 λ 0.95 per decision, clip 0.2, 4 epochs,
   minibatch 1024, Adam (actor 3e-4, critic 1e-3), first 3 iterations critic only. **Anti-forgetting: KL to the frozen r2 reference policy
   N(0, 0.3)** (β 0.03) + the frozen backbone (r2's plan itself cannot drift). No BC term (nothing trainable can forget the plan).
4. **Scenario mix** (`rl.MIX`, training-range layouts only, held=False): uns 42 % + uns forced all-way 13 % + procedural signalised training maps 15 %
   (`maps.random_map`; Y / 5-way layouts exist only as held-out EVAL maps, so they are NOT trained on) = 70 % intersections;
   obstacle 6, rotary 7, dead-end 5, alley 7, school 5 = 30 %.
   Seeds: RL 93,000,000 + 1,000,000·k; control data 94,000,000 + 1,000,000·k; sanity / mini-eval 95,000,000+ (all never used: grep of all
   drive_sim* code/docs; data ≤ 91.2 M, EVAL-R1 ≥ 1.0e9, diag 1.51e9).
5. **Sanity (before long runs)**: `sanity_rl.py` on 240 sanity seeds: expert > r2 ≳ r2+noise >> random-offset and still-forever returns.
   Short run (seed 0, first 10–20 iterations, mini-eval 96 seeds every 10 it): success must stay within noise of r2's (≥ r2 − 5 of 96),
   watch timeout, still-fraction, non-fault-collision and speed for reward hacking. If it collapses, fix before seeds 1, 2.
6. **Arms** (seeds 0, 1, 2 each, same simulator-episode budget = 1,920 training episodes per seed):
   - RL: PPO as above.
   - CONTROL (DAgger/BC): r2 drives 1,920 episodes of the same mix (seeds 94 M + 1 M·k), the expert labels (DUAL11 -> wps_fix11, every 2nd step,
     STUCK_CUT 100 as in r2). Fine-tune ALL r2 weights from r2 with the r2 recipe (all r2 files, weights, bucket shares) plus new buckets
     `<family>/cdag` = 15 % of every batch (other buckets × 0.85), 3,000 steps, batch 512, OneCycle max lr 1.5e-4, family loss-share abort 40 %.
   One GPU job at a time, GPU ≤ ~70 %; checkpoints every iteration (RL) / 500 steps (control), resumable (`bash pipe_rl1.sh`).
7. **Decision rule** (FULL EVAL-R1, 4,750 episodes, paired by seed vs r2 = r2_s4 json):
   (D1) RL 3-seed mean success ≥ r2 − 2 pp on EVERY family; (D2) RL 3-seed mean total at-fault rate ≤ r2's (56 / 4,750);
   (D3) seed range of post-turn violations ≤ 2; (D4) unsignalised at-fault pooled over the 3 seeds (3 × 1,050 pairs vs r2's same seeds)
   lower than r2 with exact two-sided McNemar p < 0.1.
   If all pass: the best RL seed by summary score (ties -> fewer at-fault) that individually has every family ≥ r2 − 2 pp and at-fault ≤ r2
   -> `drive_sim_rl1/data/student_rl1.pt` (= rl1). Otherwise r2 stays official. The control arm gets the same table and D1–D4 check, reported
   separately (it cannot become rl1). Reported, not in the rule: per-family McNemar (failures, at-fault) per seed vs r2, RL vs control.
