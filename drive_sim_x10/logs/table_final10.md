# table final10 (2026-12-10 16:46:13)

| model | rot | uns | obs | clo | aly | sch | turnaround | contacts | post-turn red | overshoot mean / max (m) | >0.3 m | fault total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | 182 (3) | 168 (1) | 181 (0) | 200 (0) | 200 (0) | 200 (0) | 110/110 | 0 | 0 | -0.246 / -0.232 | 0/110 | 4 |
| expertfix | 182 (3) | 168 (1) | 181 (0) | 200 (0) | 200 (0) | 200 (0) | 110/110 | 0 | 0 | -0.403 / -0.403 | 0/110 | 4 |
| s2 | 161 (13) | 114 (16) | 135 (41) | 90 (0) | 200 (0) | 200 (0) | 0/110 | 0 | 0 | -1.535 / -1.384 | 0/67 | 70 |
| s8s0 | 150 (19) | 141 (20) | 169 (10) | 169 (28) | 200 (0) | 200 (0) | 79/110 | 28 | 3 | 0.48 / 0.994 | 62/110 | 77 |
| c10f_s0 | 174 (11) | 162 (12) | 173 (5) | 190 (5) | 200 (0) | 200 (0) | 100/110 | 0 | 5 | -0.655 / -0.323 | 0/110 | 33 |
| c10c_s0 | 176 (14) | 162 (12) | 180 (5) | 182 (0) | 200 (0) | 200 (0) | 92/110 | 0 | 17 | -0.131 / -0.002 | 0/110 | 31 |
| c10f_s1 | 175 (15) | 148 (15) | 169 (7) | 184 (1) | 200 (0) | 200 (0) | 94/110 | 0 | 15 | -0.544 / -0.167 | 0/110 | 38 |
| c10c_s1 | 177 (12) | 154 (7) | 173 (5) | 192 (0) | 200 (0) | 200 (0) | 102/110 | 0 | 8 | -0.133 / 0.038 | 0/110 | 24 |

## McNemar (only first / only second, p)
- expert vs s2 rot: 24/3 p=4.92e-05
- expert vs s2 uns: 61/7 p=7.39e-12
- expert vs s2 obs: 57/11 p=1.28e-08
- expert vs s2 clo: 110/0 p=1.54e-33
- expert vs s2 aly: 0/0 p=1
- expert vs s2 sch: 0/0 p=1
- expertfix vs s2 rot: 24/3 p=4.92e-05
- expertfix vs s2 uns: 61/7 p=7.39e-12
- expertfix vs s2 obs: 57/11 p=1.28e-08
- expertfix vs s2 clo: 110/0 p=1.54e-33
- expertfix vs s2 aly: 0/0 p=1
- expertfix vs s2 sch: 0/0 p=1
- s8s0 vs s2 rot: 15/26 p=0.117
- s8s0 vs s2 uns: 44/17 p=0.00073
- s8s0 vs s2 obs: 39/5 p=1.41e-07
- s8s0 vs s2 clo: 79/0 p=3.31e-24
- s8s0 vs s2 aly: 0/0 p=1
- s8s0 vs s2 sch: 0/0 p=1
- c10f_s0 vs s2 rot: 22/9 p=0.0294
- c10f_s0 vs s2 uns: 54/6 p=9.72e-11
- c10f_s0 vs s2 obs: 41/3 p=1.62e-09
- c10f_s0 vs s2 clo: 100/0 p=1.58e-30
- c10f_s0 vs s2 aly: 0/0 p=1
- c10f_s0 vs s2 sch: 0/0 p=1
- c10c_s0 vs s2 rot: 26/11 p=0.0201
- c10c_s0 vs s2 uns: 56/8 p=5.56e-10
- c10c_s0 vs s2 obs: 47/2 p=4.36e-12
- c10c_s0 vs s2 clo: 92/0 p=4.04e-28
- c10c_s0 vs s2 aly: 0/0 p=1
- c10c_s0 vs s2 sch: 0/0 p=1
- c10f_s1 vs s2 rot: 25/11 p=0.0288
- c10f_s1 vs s2 uns: 49/15 p=2.44e-05
- c10f_s1 vs s2 obs: 39/5 p=1.41e-07
- c10f_s1 vs s2 clo: 94/0 p=1.01e-28
- c10f_s1 vs s2 aly: 0/0 p=1
- c10f_s1 vs s2 sch: 0/0 p=1
- c10c_s1 vs s2 rot: 27/11 p=0.0139
- c10c_s1 vs s2 uns: 51/11 p=2.78e-07
- c10c_s1 vs s2 obs: 40/2 p=4.11e-10
- c10c_s1 vs s2 clo: 102/0 p=3.94e-31
- c10c_s1 vs s2 aly: 0/0 p=1
- c10c_s1 vs s2 sch: 0/0 p=1
- expert vs s8s0 rot: 37/5 p=4.43e-07
- expert vs s8s0 uns: 34/7 p=2.53e-05
- expert vs s8s0 obs: 27/15 p=0.0884
- expert vs s8s0 clo: 31/0 p=9.31e-10
- expert vs s8s0 aly: 0/0 p=1
- expert vs s8s0 sch: 0/0 p=1
- expertfix vs s8s0 rot: 37/5 p=4.43e-07
- expertfix vs s8s0 uns: 34/7 p=2.53e-05
- expertfix vs s8s0 obs: 27/15 p=0.0884
- expertfix vs s8s0 clo: 31/0 p=9.31e-10
- expertfix vs s8s0 aly: 0/0 p=1
- expertfix vs s8s0 sch: 0/0 p=1
- s2 vs s8s0 rot: 26/15 p=0.117
- s2 vs s8s0 uns: 17/44 p=0.00073
- s2 vs s8s0 obs: 5/39 p=1.41e-07
- s2 vs s8s0 clo: 0/79 p=3.31e-24
- s2 vs s8s0 aly: 0/0 p=1
- s2 vs s8s0 sch: 0/0 p=1
- c10f_s0 vs s8s0 rot: 29/5 p=3.86e-05
- c10f_s0 vs s8s0 uns: 27/6 p=0.000324
- c10f_s0 vs s8s0 obs: 6/2 p=0.289
- c10f_s0 vs s8s0 clo: 27/6 p=0.000324
- c10f_s0 vs s8s0 aly: 0/0 p=1
- c10f_s0 vs s8s0 sch: 0/0 p=1
- c10c_s0 vs s8s0 rot: 31/5 p=1.29e-05
- c10c_s0 vs s8s0 uns: 27/6 p=0.000324
- c10c_s0 vs s8s0 obs: 12/1 p=0.00342
- c10c_s0 vs s8s0 clo: 25/12 p=0.047
- c10c_s0 vs s8s0 aly: 0/0 p=1
- c10c_s0 vs s8s0 sch: 0/0 p=1
- c10f_s1 vs s8s0 rot: 30/5 p=2.24e-05
- c10f_s1 vs s8s0 uns: 17/10 p=0.248
- c10f_s1 vs s8s0 obs: 5/5 p=1
- c10f_s1 vs s8s0 clo: 22/7 p=0.00813
- c10f_s1 vs s8s0 aly: 0/0 p=1
- c10f_s1 vs s8s0 sch: 0/0 p=1
- c10c_s1 vs s8s0 rot: 34/7 p=2.53e-05
- c10c_s1 vs s8s0 uns: 22/9 p=0.0294
- c10c_s1 vs s8s0 obs: 7/3 p=0.344
- c10c_s1 vs s8s0 clo: 29/6 p=0.000117
- c10c_s1 vs s8s0 aly: 0/0 p=1
- c10c_s1 vs s8s0 sch: 0/0 p=1
- c10f_s0 vs c10c_s0 rot: 7/9 p=0.804
- c10f_s0 vs c10c_s0 uns: 5/5 p=1
- c10f_s0 vs c10c_s0 obs: 0/7 p=0.0156
- c10f_s0 vs c10c_s0 clo: 16/8 p=0.152
- c10f_s0 vs c10c_s0 aly: 0/0 p=1
- c10f_s0 vs c10c_s0 sch: 0/0 p=1
- c10f_s1 vs c10c_s1 rot: 7/9 p=0.804
- c10f_s1 vs c10c_s1 uns: 5/11 p=0.21
- c10f_s1 vs c10c_s1 obs: 0/4 p=0.125
- c10f_s1 vs c10c_s1 clo: 7/15 p=0.134
- c10f_s1 vs c10c_s1 aly: 0/0 p=1
- c10f_s1 vs c10c_s1 sch: 0/0 p=1

## arms (mean, min-max over training seeds)
- fix: turn_ok 97.0 [94-100], contacts 0.0 [0-0], ov_mean -0.6 [-0.655--0.544], ov_max -0.245 [-0.323--0.167], post_red 10.0 [5-15], obs_fault 6.0 [5-7], fault_total 35.5 [33-38], rot_ok 174.5 [174-175], uns_ok 155.0 [148-162], obs_ok 171.0 [169-173], clo_ok 187.0 [184-190], aly_ok 200.0 [200-200], sch_ok 200.0 [200-200]
- ctl: turn_ok 97.0 [92-102], contacts 0.0 [0-0], ov_mean -0.132 [-0.133--0.131], ov_max 0.018 [-0.002-0.038], post_red 12.5 [8-17], obs_fault 5.0 [5-5], fault_total 27.5 [24-31], rot_ok 176.5 [176-177], uns_ok 158.0 [154-162], obs_ok 176.5 [173-180], clo_ok 187.0 [182-192], aly_ok 200.0 [200-200], sch_ok 200.0 [200-200]
