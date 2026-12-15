# Cycle 1 review brief (written by main session 21:55, 2026-12-09)

Project: toy autonomous-driving sim. Rule-based expert (visible-only perception) is imitated by a transformer
student over object-list tokens (imitation + DAgger). User goal: understand Tesla-style learned driving; student
should drive as safely as the expert in unseen situations (new roads, rule-breaking agents, special situations).
Overnight goal: lower student at-fault collisions on the personality (rule-breaker) set toward expert level,
without regressions. Deadline 08:20 2026-12-10 (report at 9:00).

Root: C:/Users/a3162/AppData/Local/Temp/claude/b2ff6dea35ed22b8/b0a73375-a577-4a98-9610-8572114f0310/scratchpad/
- drive_sim/night/: eval/{expert,r3,r4,n1,n1c}.json, results.json, rca_r4_pers.json, cyc1_run.log, cyc1_base.log, night_eval.py, unseen.py
- drive_sim/: sim.py, maps.py, gen_g.py, train_g.py, model.py
- drive_sim_x/: new special scenarios (rotary, unsignalized, obstacles, dead-end w/ reverse, alley, school zone),
  SCENARIOS.md, scen.py, student_s.py, gen_s.py, train_s.py, run_s1.sh (ready, NOT launched; ~2-2.5 h CPU)

Cycle 1 facts:
- Baseline re-eval: personality 300 seeds at-fault: expert 1.7%, r4 3.0% (earlier claim "6%" was 100-seed noise, corrected to user).
- RCA r4 (300): 40 failures = 23 timeout, 9 at-fault, 7 unavoidable, 1 red. 5/9 at-fault & 22/23 timeouts shared with expert on same seed. All at-fault inside junction box, mostly left turns on green.
- Change n1: +1 DAgger round, danger-heavy traffic (ambush 0.85), 1500 eps, continue-train from r4 (lr 5e-4, 2700 steps). Control n1c: same recipe, normal mix.
- Results success/at-fault/timeout:
  pers300: expert .877/.017/.087  r4 .867/.030/.077  n1 .883/.017/.073  n1c .873/.023/.080
  persbig1000 (seeds 500000-500999): expert .903/.007/.071  r4 .897/.014/.064  n1 .899/.015/.062  n1c .904/.014/.061
  yjunc50 (unseen type): expert .82/.06  r4 .86/.08  n1 .88/.06  n1c .84/.08
  five50 (unseen type): expert .88/.04  r4 .80/.06  n1 .82/.06  n1c .84/.04
  original/5 held-out maps: n1 and n1c ~= r4 (no regression; tee n1c 1 at-fault).
- Single training run per model (no training-seed repeats).

Open choice for cycle 2 (CPU can run one heavy job at a time):
 A) Launch s1: retrain student with new input interface on procedural+personality+6 special scenarios (warm start from r4).
 B) Improve expert's in-junction left turn vs sudden-braking cars / dashing pedestrians, relabel, retrain.
 C) Something else (e.g. fix expert deadlock timeouts; multiple training seeds; history input for others' velocity).
