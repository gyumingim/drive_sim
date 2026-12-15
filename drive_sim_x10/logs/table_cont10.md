# table cont10 (2026-12-10 17:02:13)

| model | rot | uns | obs | clo | aly | sch | turnaround | contacts | post-turn red | overshoot mean / max (m) | >0.3 m | fault total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expertx9 | 186 (2) | 165 (1) | 182 (0) | 200 (0) | 200 (0) | 200 (0) | 102/102 | 0 | 0 | None / None | 0/0 | 3 |
| s2x9 | 161 (20) | 123 (10) | 147 (34) | 98 (2) | 200 (0) | 200 (0) | 0/102 | 2 | 0 | None / None | 0/0 | 66 |
| s8s0 | 168 (12) | 149 (10) | 174 (6) | 177 (20) | 200 (0) | 200 (0) | 79/102 | 17 | 3 | 0.46 / 0.981 | 56/102 | 48 |
| c10f_s0 | 180 (13) | 161 (13) | 177 (6) | 191 (3) | 200 (0) | 200 (0) | 93/102 | 0 | 5 | -0.658 / -0.243 | 0/102 | 35 |
| c10c_s0 | 182 (10) | 161 (10) | 178 (10) | 190 (1) | 200 (0) | 200 (0) | 92/102 | 0 | 9 | -0.14 / 0.032 | 0/102 | 31 |
| c10f_s1 | 181 (15) | 156 (12) | 171 (5) | 190 (0) | 200 (0) | 200 (0) | 92/102 | 0 | 10 | -0.588 / -0.167 | 0/102 | 32 |
| c10c_s1 | 184 (12) | 161 (8) | 171 (9) | 193 (1) | 200 (0) | 200 (0) | 95/102 | 0 | 6 | -0.126 / 0.018 | 0/102 | 30 |

## McNemar (only first / only second, p)
- expertx9 vs s8s0 rot: 22/4 p=0.000534
- expertx9 vs s8s0 uns: 25/9 p=0.00904
- expertx9 vs s8s0 obs: 19/11 p=0.2
- expertx9 vs s8s0 clo: 23/0 p=2.38e-07
- expertx9 vs s8s0 aly: 0/0 p=1
- expertx9 vs s8s0 sch: 0/0 p=1
- s2x9 vs s8s0 rot: 12/19 p=0.281
- s2x9 vs s8s0 uns: 13/39 p=0.00041
- s2x9 vs s8s0 obs: 4/31 p=3.47e-06
- s2x9 vs s8s0 clo: 0/79 p=3.31e-24
- s2x9 vs s8s0 aly: 0/0 p=1
- s2x9 vs s8s0 sch: 0/0 p=1
- c10f_s0 vs s8s0 rot: 21/9 p=0.0428
- c10f_s0 vs s8s0 uns: 20/8 p=0.0357
- c10f_s0 vs s8s0 obs: 11/8 p=0.648
- c10f_s0 vs s8s0 clo: 21/7 p=0.0125
- c10f_s0 vs s8s0 aly: 0/0 p=1
- c10f_s0 vs s8s0 sch: 0/0 p=1
- c10c_s0 vs s8s0 rot: 21/7 p=0.0125
- c10c_s0 vs s8s0 uns: 23/11 p=0.0576
- c10c_s0 vs s8s0 obs: 13/9 p=0.523
- c10c_s0 vs s8s0 clo: 22/9 p=0.0294
- c10c_s0 vs s8s0 aly: 0/0 p=1
- c10c_s0 vs s8s0 sch: 0/0 p=1
- c10f_s1 vs s8s0 rot: 22/9 p=0.0294
- c10f_s1 vs s8s0 uns: 18/11 p=0.265
- c10f_s1 vs s8s0 obs: 6/9 p=0.607
- c10f_s1 vs s8s0 clo: 18/5 p=0.0106
- c10f_s1 vs s8s0 aly: 0/0 p=1
- c10f_s1 vs s8s0 sch: 0/0 p=1
- c10c_s1 vs s8s0 rot: 23/7 p=0.00522
- c10c_s1 vs s8s0 uns: 21/9 p=0.0428
- c10c_s1 vs s8s0 obs: 8/11 p=0.648
- c10c_s1 vs s8s0 clo: 23/7 p=0.00522
- c10c_s1 vs s8s0 aly: 0/0 p=1
- c10c_s1 vs s8s0 sch: 0/0 p=1
- c10f_s0 vs c10c_s0 rot: 7/9 p=0.804
- c10f_s0 vs c10c_s0 uns: 9/9 p=1
- c10f_s0 vs c10c_s0 obs: 4/5 p=1
- c10f_s0 vs c10c_s0 clo: 9/8 p=1
- c10f_s0 vs c10c_s0 aly: 0/0 p=1
- c10f_s0 vs c10c_s0 sch: 0/0 p=1
- c10f_s1 vs c10c_s1 rot: 5/8 p=0.581
- c10f_s1 vs c10c_s1 uns: 3/8 p=0.227
- c10f_s1 vs c10c_s1 obs: 5/5 p=1
- c10f_s1 vs c10c_s1 clo: 6/9 p=0.607
- c10f_s1 vs c10c_s1 aly: 0/0 p=1
- c10f_s1 vs c10c_s1 sch: 0/0 p=1

## arms (mean, min-max over training seeds)
- fix: turn_ok 92.5 [92-93], contacts 0.0 [0-0], ov_mean -0.623 [-0.658--0.588], ov_max -0.205 [-0.243--0.167], post_red 7.5 [5-10], obs_fault 5.5 [5-6], fault_total 33.5 [32-35], rot_ok 180.5 [180-181], uns_ok 158.5 [156-161], obs_ok 174.0 [171-177], clo_ok 190.5 [190-191], aly_ok 200.0 [200-200], sch_ok 200.0 [200-200]
- ctl: turn_ok 93.5 [92-95], contacts 0.0 [0-0], ov_mean -0.133 [-0.14--0.126], ov_max 0.025 [0.018-0.032], post_red 7.5 [6-9], obs_fault 9.5 [9-10], fault_total 30.5 [30-31], rot_ok 183.0 [182-184], uns_ok 161.0 [161-161], obs_ok 174.5 [171-178], clo_ok 191.5 [190-193], aly_ok 200.0 [200-200], sch_ok 200.0 [200-200]
