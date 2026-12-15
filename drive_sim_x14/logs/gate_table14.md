# cyc14 gate (seeds 9,700,000– uns held 300 + 9,710,000– all-way 100; 9,720,000– rot/obs/aly/sch 100, clo 200). ok (at-fault)
created 2026-12-11 04:20:43

| model | rot | uns | uns_aw | obs | clo | aly | sch | turnaround | post-turn viol | at-fault total | A1 viol | A2 turn | A3 fam | A4 fault | PASS | gate sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s10 | 89 (7) | 247 (13) | 91 (5) | 86 (8) | 199 (1) | 99 (0) | 100 (0) | 99/100 | 0 | 34 | | | | | ref | 911 |
| c14f_s0 | 90 (7) | 251 (12) | 95 (1) | 89 (5) | 199 (0) | 99 (0) | 100 (0) | 99 | 1 | 25 | ok | ok | ok | ok | PASS | 923 |
| c14f_s1 | 90 (5) | 245 (13) | 97 (1) | 89 (6) | 195 (0) | 100 (0) | 100 (0) | 95 | 5 | 25 | FAIL | FAIL | ok | ok | fail | 916 |
| c14f_s2 | 92 (5) | 247 (13) | 93 (5) | 83 (9) | 182 (2) | 98 (0) | 100 (0) | 82 | 16 | 34 | FAIL | FAIL | FAIL | ok | fail | 895 |
| c14g_s0 | 88 (8) | 251 (13) | 93 (3) | 91 (4) | 173 (1) | 100 (0) | 100 (0) | 73 | 26 | 29 | FAIL | FAIL | FAIL | FAIL | fail | 896 |
| c14g_s1 | 90 (6) | 248 (12) | 91 (5) | 87 (5) | 186 (1) | 100 (0) | 100 (0) | 86 | 13 | 29 | FAIL | FAIL | FAIL | FAIL | fail | 902 |

A4 arm-level (pooled over the arm checkpoints vs s10 on the same seeds; only-cand / only-s10 at-fault, exact McNemar):
- F allway: 15 -> 7 (s10 rows x3), 4/12 p=0.0768 LOWER (p<0.1)
- F uns_all: 54 -> 45 (s10 rows x3), 25/34 p=0.2976 
- G allway: 10 -> 8 (s10 rows x2), 3/5 p=0.7266 
- G uns_all: 36 -> 33 (s10 rows x2), 19/22 p=0.7552 

passing: ['c14f_s0'] -> adopt: c14f_s0
