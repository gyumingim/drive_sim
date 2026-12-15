# table final10 (2026-12-10 19:39:06)

| model | rot | uns | obs | clo | aly | sch | turnaround | contacts | post-turn stop viol | post-turn car coll | uns stop viol | fault total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | 182 (3) | 168 (1) | 181 (0) | 200 (0) | 200 (0) | 200 (0) | 110/110 | 0 | 0 | 0 | 0 | 4 |
| s2 | 161 (13) | 114 (16) | 135 (41) | 90 (0) | 200 (0) | 200 (0) | 0/110 | 0 | 0 | 0 | 40 | 70 |
| s9 | 177 (12) | 154 (7) | 173 (5) | 192 (0) | 200 (0) | 200 (0) | 102/110 | 0 | 8 | 0 | 5 | 24 |
| c11c_s0 | - | - | - | 184 (1) | - | - | 94/109 | 0 | 15 | 0 | None | 1 |
| c11c_s1 | - | - | - | 196 (1) | - | - | 106/110 | 0 | 3 | 1 | None | 1 |
| c11f_s0 | - | - | - | 198 (2) | - | - | 108/109 | 0 | 0 | 1 | None | 2 |
| c11f_s1 | - | - | - | 199 (1) | - | - | 109/110 | 0 | 0 | 1 | None | 1 |
| c11s_s0 | - | - | - | 199 (1) | - | - | 109/110 | 0 | 0 | 1 | None | 1 |
| c11s_s1 | - | - | - | 192 (2) | - | - | 102/110 | 0 | 6 | 2 | None | 2 |

## McNemar (only first / only second, p)
- expert vs s2 rot: 24/3 p=4.92e-05
- expert vs s2 uns: 61/7 p=7.39e-12
- expert vs s2 obs: 57/11 p=1.28e-08
- expert vs s2 clo: 110/0 p=1.54e-33
- expert vs s2 aly: 0/0 p=1
- expert vs s2 sch: 0/0 p=1
- s9 vs s2 rot: 27/11 p=0.0139
- s9 vs s2 uns: 51/11 p=2.78e-07
- s9 vs s2 obs: 40/2 p=4.11e-10
- s9 vs s2 clo: 102/0 p=3.94e-31
- s9 vs s2 aly: 0/0 p=1
- s9 vs s2 sch: 0/0 p=1
- c11c_s0 vs s2 clo: 94/0 p=1.01e-28
- c11c_s1 vs s2 clo: 106/0 p=2.47e-32
- c11f_s0 vs s2 clo: 108/0 p=6.16e-33
- c11f_s1 vs s2 clo: 109/0 p=3.08e-33
- c11s_s0 vs s2 clo: 109/0 p=3.08e-33
- c11s_s1 vs s2 clo: 102/0 p=3.94e-31
- expert vs s9 rot: 12/7 p=0.359
- expert vs s9 uns: 24/10 p=0.0243
- expert vs s9 obs: 25/17 p=0.28
- expert vs s9 clo: 8/0 p=0.00781
- expert vs s9 aly: 0/0 p=1
- expert vs s9 sch: 0/0 p=1
- s2 vs s9 rot: 11/27 p=0.0139
- s2 vs s9 uns: 11/51 p=2.78e-07
- s2 vs s9 obs: 2/40 p=4.11e-10
- s2 vs s9 clo: 0/102 p=3.94e-31
- s2 vs s9 aly: 0/0 p=1
- s2 vs s9 sch: 0/0 p=1
- c11c_s0 vs s9 clo: 7/15 p=0.134
- c11c_s1 vs s9 clo: 7/3 p=0.344
- c11f_s0 vs s9 clo: 8/2 p=0.109
- c11f_s1 vs s9 clo: 8/1 p=0.0391
- c11s_s0 vs s9 clo: 8/1 p=0.0391
- c11s_s1 vs s9 clo: 8/8 p=1
- c11f_s0 vs c11c_s0 clo: 15/1 p=0.000519
- c11s_s0 vs c11c_s0 clo: 15/0 p=6.1e-05
- c11f_s1 vs c11c_s1 clo: 4/1 p=0.375
- c11s_s1 vs c11c_s1 clo: 4/8 p=0.388

## arms (mean, min-max over training seeds)
- fix: turn_ok 108.5 [108-109], contacts 0.0 [0-0], post_red 0.0 [0-0], post_car 1.0 [1-1], fault_total 1.5 [1-2], clo_ok 198.5 [198-199]
- ctl: turn_ok 100.0 [94-106], contacts 0.0 [0-0], post_red 9.0 [3-15], post_car 0.5 [0-1], fault_total 1.0 [1-1], clo_ok 190.0 [184-196]
- scale: turn_ok 105.5 [102-109], contacts 0.0 [0-0], post_red 3.0 [0-6], post_car 1.5 [1-2], fault_total 1.5 [1-2], clo_ok 195.5 [192-199]
