# cyc9 decisions (written before any cyc9 gate / final result)

## 2026-12-10 12:52:20 — gate change, candidates, adoption rule
Written after Phase-1 diagnosis (diag seeds only), BEFORE any gate evaluation of cyc9 candidates and before any 910000.. run.

1. **Code**: x9 = x8 + one controller fix (`scen.SWorld.control`, flag `CTRL_FIX9`, default on): deadzone brake acts against the current
   motion. All cyc9 gate/final numbers of every model (s2, s7, iter2s, s8, expert) are produced with x9 code. Night suites (sim.World / maps.GWorld)
   do not use `SWorld.control` -> their x8 results are reused for s2 (`../drive_sim_x8/data/eval_s/s2_ref8.json`) and s7 / s7s*_iter2
   (`../drive_sim_x8/data/eval_s/s7s*_iter*.json`); s8 candidates are run on the night suites.
2. **Gate = gate2 rules unchanged, except** clo is judged on dev 900050..099 (50) + **dev extension 905000..905149 (150)** = 200 clo episodes
   (expected ~90 turnarounds >= 60) so contacts can be detected (`gate3.py`, `gate_eval9.sh`). clo at-fault (fixed scoring: any static
   barrier/curb contact = fault) <= reference + 1 on those 200. Target family = clo. Reference = **s2_ref9** (s2 re-run with x9 code on all scen dev sets).
3. **Candidates**: s8s0, s8s1 (the one DAgger-round checkpoint per training seed); also s7, s7s0_iter2, s7s1_iter2 re-evaluated under x9 code
   (controller-fix-only candidates, no retraining).
4. **Adoption rule**: among candidates with GATE PASS vs s2_ref9, adopt the one with the highest dev success total
   (rot+uns(100)+obs+clo(200)+aly+sch); ties -> fewer clo contacts. If none passes, the official baseline stays s2 and the best candidate
   is reported only as "provisional, gate FAIL". Gate results are also reported vs s7 (x9 code) for information, not for adoption.
5. **Final**: new seeds 910000..910199 (200/family) for expert, s2, s7, s8s0, s8s1 (+ adopted/iter2 if relevant); old 900100..299 for continuity.
   Final seeds are not used for any choice.

## 2026-12-10 13:43:19 — gate results (appended after the gate; rule above unchanged)
- All 5 candidates **GATE FAIL** vs s2_ref9 (clo at-fault > 0+1): s7_x9 20, s8s0 20, s8s1 38, s7s0_iter2_x9 **2** (1 barrier contact + 1 car), s7s1_iter2_x9 17.
- Per rule: **no adoption; official baseline stays s2.** Night suites of s8s0/s8s1 still running at this time (cannot change a FAIL).
- Final 910000.. will be run for expert, s2, s7, s8s0, s8s1, s7s0_iter2, s7s1_iter2 (report only; final seeds choose nothing).
