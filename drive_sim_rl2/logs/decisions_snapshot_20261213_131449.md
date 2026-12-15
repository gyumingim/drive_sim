# rl2 decisions (second, larger RL attempt on intersection gap / turn-taking, with a DAgger/BC control arm)

## 2026-12-13 — written BEFORE any rl2 sanity run, training or evaluation result

0. **Code**: drive_sim_rl2 = copy of drive_sim_rl1 code (sim, scoring, expert, controller, tokens, EVAL-R1 `evalr1.py` unchanged).
   New / changed: `short.py` (sources incl. short-start), `scen_y5.py` (training-range unsignalized Y / 5-way), `rl_head.py` (gate + offset),
   `rl.py` (Driver with gate, short-start worlds), `rl_gpu.py` (joint log-prob, two KL terms), `train_rl.py`, `sanity_rl2.py`, `gen_ctl.py`
   (short-start worlds), `r1data.CTL_FILE` -> drive_sim_rl2, queue / table / export scripts.
   Baseline = official r2 = `data/student_r2.pt` (= r2_s4, sha256 db517636…). r2_s3 / r2_s4 / r2_s5 / expert EVAL-R1 jsons are reused (copied from rl1).
1. **Lessons from rl1 used here**: (a) ~10x experience, (b) many more critical decision moments per episode (short-start), (c) explicit
   go / wait action at the approach (the rl1 offset alone could not express 'wait for the gap'), (d) disjoint seed ranges, (e) regression to the
   mean is measured directly (control arm on the same mix + r2 sibling seeds reported on every table), (f) the 'red' outcome counts as failure.
2. **Short-start episodes** (`short.py`): the unsignalized map is built exactly as usual (training-range, held=False); then ego s0 = stop line
   (box0 − 3.5) − U(15, 30) m, v0 = U(3, 8) m/s, warm-up 120 + U(0, 100) steps (traffic in motion, random arrival phase), goal = box1 + 10 m
   (full: box1 + 30), max_steps 600. Sources: `su` (natural control mix: all-way 40 %, two-way 60 % -> minor-stop / unprotected-left / priority),
   `saw` (all-way stop forced), `sy5` (training-range unsignalized Y / 5-way; EVAL Y / 5 layouts — signalised, arms −90/30/150°, H 8 and 45° diagonal,
   H 14 — are excluded: Y arm angles 100–145° with the both-in-115–125° case redrawn, 5-way diagonal 28–62° with 40–50° redrawn, random rotation).
   NOTE: training on Y / 5-way shapes makes EVAL-R1's 'unseen' family less unseen — this applies to RL and control equally.
   Map names get a `_<src>` suffix (bug guard: the student caches map tensors by name; su / saw of one seed share the base name).
3. **Scenario mix** (`short.MIX2`): short-start 75 % (su 40, saw 20, sy5 15) + full-length other families 25 % (procedural signalised maps 7,
   obstacle 4, rotary 4, dead-end 3, alley 4, school 3) for anti-forgetting.
4. **Action (RL arm)**: r2 network FROZEN. Head on the frozen ego feature (plan-head LayerNorm output, 64) + v, plan length, first-wp distance,
   distance to the junction box (/20, clipped), in-zone flag (69 inputs), decided every 0.4 s:
   - speed offset u ~ N(mu, std) re-timing r2's own path (as rl1), std start 0.25 (clamp 0.08–0.5), everywhere in normal driving;
   - **gate** wait ~ Bernoulli(sigmoid(logit)), only in the approach zone of unsignalized junctions (ego front from 28 m before to 1.5 m past
     the box entry); wait = hold plan (controller brakes / stays). Initial logit −3 (p 0.047).
   Zero-init: mu ≡ 0, logit ≡ −3 -> deterministic policy (mean u, wait iff logit > 0) is exactly r2 (checked in sanity B: r2 vs det-zero-head).
   Eval = deterministic. Not chosen: unfreezing the last transformer block (would need token storage per decision and GPU forward in the
   rollouts; rl1's critic explained variance 0.9 on the frozen feature shows the feature carries the needed state).
5. **Reward** = rl1 (passed sanity): +0.02 / m progress; −4 per stop-sign violation; jerk −0.001·min(|jerk|,30)·dt; terminal ok +3,
   at-fault −8, non-fault collision 0, off-route −4, timeout −2. No extra blocking reward unless sanity shows stand-still is not clearly worst.
6. **PPO**: 96 episodes / iteration, 210 iterations = **20,160 training episodes per seed**; GAE γ 0.99 λ 0.95 per decision, advantage
   normalisation, clip 0.2, 4 epochs, minibatch 2048, Adam actor 3e-4 / critic 1e-3, grad-clip 0.5, first 5 iterations critic only.
   **Anti-forgetting**: frozen trunk (r2's plan cannot drift) + KL to the r2 reference: u: KL(N(mu,std)‖N(0,0.25)) β 0.03; gate: KL(Bern(p)‖Bern(0.047)) β 0.01.
   Per-iteration log: outcome counts by source, timeout, still fraction, non-fault collisions, wait rate in the zone, mean |mu|, std, approx-KL,
   explained variance. Mini-eval (120 seeds, deterministic, mix MIX2) every 30 iterations — collapse watch only, never used for selection
   (the final iteration is the model). Collapse rule (seed 0 checked before seeds 1, 2): mini ok ≥ r2 − 6, timeout ≤ r2 + 6, at-fault ≤ r2 + 3.
7. **Seeds (disjoint ranges)**: RL training 200,000,000 + 10,000,000·k (k = 0,1,2; ≤ 20,160 used each); control data 230,000,000 + 10,000,000·k;
   sanity / validity 260,000,000–260,399,999; mini-eval 260,400,000–260,400,119; **INT-2** 2,010,000,000–2,050,000,199 (below);
   EVAL-R1 1,010,000,000–1,081,000,249 (unchanged). Earlier projects used ≤ 95.1 M and diag 1.51e9 / 1.511e9 (grep of all drive_sim* code).
   Torch seeds: RL K, control fine-tune 20 + K.
8. **CONTROL arm (DAgger/BC)**: r2 drives 20,160 episodes of the same MIX2 (incl. short-start) on the control seeds; the expert labels
   (DUAL11 -> wps_fix11, every 2nd step, STUCK_CUT 100 as r2). Fine-tune ALL r2 weights from r2 with the r2 recipe + new buckets
   `<family>/cdag` = 20 % of every batch (other buckets × 0.80), 4,000 steps, batch 512, OneCycle max lr 1.5e-4, loss-share abort 40 %.
   Same simulator-episode budget as RL (20,160 per seed). Mixed variables (RL vs control): policy class (frozen trunk + head vs all weights)
   and learning signal (reward vs expert labels).
9. **INT-2** (new, pre-registered, never used for training or selection; full-length episodes, run with the EVAL-R1 job code):
   uns2_t (training-range geometry, natural control mix) 800 seeds from 2,010,000,000; uns2_h (held-out geometry) 600 from 2,020,000,000;
   uns2_aw (all-way forced) 600 from 2,030,000,000 = **2,000 unsignalized**; plus Y 200 (EVAL 'yjunc' layout, signalised) from 2,040,000,000 and
   5-way 200 (see Amendment A4: 100 + 100) from 2,050,000,000. Models: r2_s4, r2_s3, r2_s5, expert, rl_s0..2, ctl_s0..2.
10. **Decision rule** (vs r2_s4, paired by episode seed):
   - D1: arm 3-seed mean success ≥ r2_s4 − 2 pp on EVERY EVAL-R1 family.
   - D2: arm 3-seed mean total at-fault on EVAL-R1 ≤ r2_s4 (56 / 4,750).
   - D3: seed range of post-turn violations ≤ 2.
   - D4: unsignalized at-fault (episode-level) pooled over the 3 seeds lower than r2_s4 with exact two-sided McNemar p < 0.1 on INT-2's 2,000
     unsignalized episodes AND on EVAL-R1's uns family (1,050).
   - D5: RL unsignalized at-fault on INT-2 lower than CONTROL, pooled over the 3 seed pairs (rl_sk vs ctl_sk), McNemar p < 0.1.
   Adopt: if the RL arm passes D1–D5, the best RL seed by EVAL-R1 summary score (ties -> fewer at-fault) that individually has every family
   ≥ r2_s4 − 2 pp and at-fault ≤ r2_s4 -> `data/student_rl2.pt` (= rl2). Otherwise r2 stays official. If no RL seed passes but control passes
   D1–D4: reported as a candidate, not adopted (no D5). Reported, not in the rule: r2 siblings (r2_s3 / r2_s5) on EVAL-R1 and INT-2 and the
   3-seed r2 mean as the realistic baseline; per-family McNemar; RL vs control per family; Y / 5-way of INT-2.
11. **Operations**: one GPU job at a time (RL PPO server or control fine-tune, sleep per step), checkpoint every iteration (RL: head + optimizer
   + RNG) / 500 steps (control), resumable `bash pipe_rl2.sh`; CPU workers 12–13 of 16 in total; status.json every ≤ 5 min.

## Amendment A — 2026-12-13 (after the first validity numbers, BEFORE any RL / control training or evaluation result)
Reason: measured cost. Under 14 CPU workers an episode costs ~0.2 s wall; the full plan (3 × 20 k RL + 3 × 20 k control + 6 EVAL-R1 + 10 INT-2)
would take ~10.5 h, over the ~9 h budget. Changes:
- A1 short-start window: warm-up 50 + U(0, 70) steps (was 120 + U(0,100)); goal box1 + 6 m (was + 10). First validity run (su, 150 seeds,
  old window): expert short 86.0 % vs full 90.7 % (borderline), r2 85.3 vs 87.3. New window (su): expert 91.3 vs 90.7, r2 92.0 vs 87.3.
  The full sanity (validity all sources + reward order) is re-run with the final window (`logs/sanity_rl2.json`).
- A2 RL episodes: **200 iterations × 96 = 19,200 per seed** (exactly 10 × rl1's 1,920). PPO updates run on the CPU (`RL_DEV=cpu`, tiny MLP,
  2 threads) — the GPU is used only by the control fine-tunes (one at a time).
- A3 CONTROL data: **one shared dataset of 19,200 r2-driven episodes** (seeds 230,000,000..230,019,199, every 2nd step labelled), used by all
  three control fine-tunes (torch seeds 20 / 21 / 22). Each control model therefore sees the same simulator-episode budget as each RL model
  (19,200), but the three control seeds differ only in training randomness, not in data (deviation from rl1; noted as a mixed variable).
  Ranges 240 M / 250 M stay unused.
- A4 INT-2 Y / 5-way: 100 + 100 (was 200 + 200); the 2,000 unsignalized episodes (D4 / D5) are unchanged.

## Amendment B — 2026-12-13 (after sanity, BEFORE any training)
- Sanity (`logs/sanity_rl2.json`, final window): reward order expert 3.52 > r2 3.33 > r2+exploration 3.14 > random 1.77 > still −1.95 (PASS);
  no spawn-in-collision (0 in all 1,800 validity + 1,200 order episodes); expert short vs full success: su 91.3 / 90.7, saw 98.7 / 99.3,
  sy5 89.3 / 91.3 (PASS, the user's validity criterion). My extra r2 check failed on sy5 only: r2 short 77.3 vs full 83.3 (timeouts 20 vs 9;
  short episodes cap at 600 steps vs 1,000, and r2 hesitates long at Y / 5-way). Interpreted as a student weakness exposed by the shorter time
  cap, not an invalid start state (the expert is unaffected) -> proceed; the pipeline gate uses: order OK, no early collisions, expert validity.
