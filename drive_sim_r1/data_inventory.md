# r1 자료 목록 (STEP A) — 2026-12-11 09:15

결론: **41 파일 쓰기** (s12 가 쓴 33 개 + 지금까지 안 쓴 8 개). 표본 845 만 → 무게 > 0 은 774 만 (학습용 736 만).
뺀 것: g14_* 3 개 (사이클 14 에서 효과 작다고 판정), 시나리오 이전 옛 지도 자료 (drive_sim/data 의 r3_*, train, train2, n1_d3, n1c_d3), x16 (중단된 사이클).

## 라벨 규칙 (모든 파일에 같게, 파일 순서와 상관없음)
- `wps_fix11` (고친 일시정지 라벨: 선 0.8 m 앞에서 서고 기다림) 이 있는 파일은 그 라벨을 씀 (c11_d0, c12_*, c13_*, p0_fresh, h15_*).
- 없는 파일은 `wps` 를 쓰되 **옛 일시정지 구역 표본 무게 0** (무신호·막다른 길, 방향 전환 아님, 정지 완료 0, 선까지 −1.5–3 m; zero_old_stop 과 같음).
  옛 선생님은 선 0.3 m 앞까지 기어가는 라벨이라 고친 라벨과 부딪힘.
- `wps_fix10` (c10_*: 후진 전환점 접근 라벨) 은 사이클 10 에서 채택 안 됨 → s12 처럼 `wps` 사용.
- s12 의 '파일 번호' 규칙을 파일마다 명시적 깃발로 바꿈 (같은 결과):
  - 옛 장애물 차선표 (r4, s1, s2): 장애물 표본 무게 0
  - 옛 방향 전환 계획기 (r4, s1, s2, s3): 방향 전환 표본 무게 0
  - 정지 완료 비트가 없는 파일 (r4–s5): 정지 구역 애매한 표본 무게 0
  - 방향 전환 표본은 판마다 150 개까지, 무게 곱 최대 ×6
- 사이클 12 통제 DAgger (c12_d0) 는 문제없음 → 그대로 씀.

## 새로 넣은 8 개와 이유
- s5_d2, s6_d3, s7s0_d1, s7s0_d2, s8s1_d1: 채택 안 된 학생이 운전한 DAgger. 라벨은 선생님 것이라 유효. 옛 일시정지 구역만 무게 0.
  s5_d2 는 학생이 정지선에서 오래 서 있던 판이 많아 애매 표본 77,700 개가 무게 0 이 됨.
- c11_x1 (s9 DAgger, 6 계열 고르게 + 지도), c11_x2 (선생님 + 잡음): 사이클 11 '자료 3배' 군 자료. 옛 라벨 → 정지 구역 무게 0.
- p0_fresh (s10 DAgger 무신호 400 판, fix11): 사이클 13 진단용으로만 만들고 학습에 안 쓴 자료.

## 뺀 것과 이유
- g14_a/c/u: 사이클 14 의 흔들기 자료 G, 효과 작다고 판정 (과제 지시).
- r3_*, train*, n1_d3, n1c_d3: 시나리오 계열 이전 (s1 이전) 의 옛 지도 전용 자료. s12 계보에서도 안 씀. 같은 종류의 r4_d* 가 이미 들어 있음.
- x16: 중단된 사이클 (진단 전용).

## 파일별 표
| 파일 | s12 에 씀 | 운전 (policy) | 판 | 표본 → 무게>0 | 계열 섞음 % | 라벨 | fix11 / fix10 | sdone | 무게 0 처리 (표본 수) |
|---|---|---|---|---|---|---|---|---|---|
| drive_sim/data/r4_d0.npz | 예 | 선생님 | 3000 | 569,672 → 569,672 | 지도만 (옛 gen_g) | wps | - / - | - | - |
| drive_sim/data/r4_d1.npz | 예 | student_r4_iter0.pt | 1500 | 255,531 → 255,531 | 지도만 (옛 gen_g) | wps | - / - | - | - |
| drive_sim/data/r4_d2.npz | 예 | student_r4_iter1.pt | 1500 | 276,968 → 276,968 | 지도만 (옛 gen_g) | wps | - / - | - | - |
| drive_sim_x/data/s1_d0.npz | 예 | 선생님 | 3000 | 504,757 → 433,970 | map 33 rot 17 uns 13 obs 10 aly 9 clo 9 sch 8 | wps | - / - | - | ambig 10519, old_man 7019, stale_obs 48428, old_stop 4821 |
| drive_sim_x/data/s1_d1.npz | 예 | student_s1_iter0.pt | 1500 | 236,854 → 202,113 | map 36 rot 15 uns 14 obs 11 sch 9 aly 9 clo 6 | wps | - / - | - | ambig 6555, stale_obs 25977, old_stop 2209 |
| drive_sim_x/data/s1_d2.npz | 예 | student_s1_iter1.pt | 1500 | 244,824 → 211,890 | map 34 rot 18 uns 14 aly 9 obs 9 clo 9 sch 8 | wps | - / - | - | ambig 6142, old_man 2184, stale_obs 21944, old_stop 2664 |
| drive_sim_x/data/s2_d0.npz | 예 | 선생님 | 2500 | 417,831 → 291,668 | map 27 obs 24 clo 20 rot 9 uns 9 aly 6 sch 5 | wps | - / - | - | ambig 8150, old_man 14361, stale_obs 99442, old_stop 4210 |
| drive_sim_x/data/s2_d1.npz | 예 | student_s2_iter0.pt | 1200 | 195,396 → 144,574 | map 30 obs 20 clo 17 rot 12 uns 10 aly 6 sch 4 | wps | - / - | - | ambig 4180, old_man 5227, stale_obs 39949, old_stop 1466 |
| drive_sim_x/data/s2_d2.npz | 예 | student_s2_iter1.pt | 1200 | 195,242 → 128,202 | obs 30 map 29 clo 13 uns 9 rot 7 aly 6 sch 5 | wps | - / - | - | ambig 1980, old_man 5366, stale_obs 58395, old_stop 1299 |
| drive_sim_x/data/s3_d0.npz | 예 | 선생님 | 2500 | 420,522 → 394,631 | map 27 obs 23 clo 20 rot 10 uns 9 aly 6 sch 5 | wps | - / - | - | ambig 7511, old_man 13750, old_stop 4630 |
| drive_sim_x/data/s3_d1.npz | 예 | student_s3_iter0.pt | 1200 | 209,020 → 185,731 | map 25 obs 22 clo 21 rot 12 uns 9 aly 6 sch 5 | wps | - / - | - | ambig 4921, old_man 16518, old_stop 1850 |
| drive_sim_x/data/s3_d2.npz | 예 | student_s3_iter1.pt | 1200 | 232,423 → 173,256 | clo 34 map 24 obs 17 uns 8 rot 8 aly 5 sch 4 | wps | - / - | - | ambig 2556, old_man 55343, old_stop 1268 |
| drive_sim_x5/data/s4_d0.npz | 예 | 선생님 | 2500 | 420,149 → 404,770 | clo 28 map 27 obs 14 rot 10 uns 10 aly 6 sch 5 | wps | - / - | - | ambig 9450, old_stop 5929 |
| drive_sim_x5/data/s4_d1.npz | 예 | student_s4_iter0.pt | 1200 | 178,910 → 174,649 | map 31 clo 22 obs 15 rot 12 uns 10 sch 6 aly 5 | wps | - / - | - | ambig 2751, old_stop 1510 |
| drive_sim_x5/data/s4_d2.npz | 예 | student_s4_iter1.pt | 1200 | 186,879 → 181,326 | map 28 clo 24 obs 15 uns 10 rot 10 aly 6 sch 6 | wps | - / - | - | ambig 3423, old_stop 2130 |
| drive_sim_x6/data/s5_d1.npz | 예 | init_s4_iter1.pt | 1200 | 199,816 → 188,581 | uns 29 obs 22 map 16 rot 11 clo 8 aly 7 sch 7 | wps | - / - | - | ambig 8342, old_stop 2893 |
| drive_sim_x6/data/s5_d2.npz | **새로** | student_s5_iter1.pt | 1199 | 259,985 → 179,933 | uns 45 map 14 obs 13 clo 9 rot 9 sch 5 aly 5 | wps | - / - | - | ambig 77700, old_stop 2352 |
| drive_sim_x7/data/s6_d0.npz | 예 | 선생님 | 600 | 115,298 → 106,138 | uns 100 | wps | - / - | O | old_stop 9160 |
| drive_sim_x7/data/s6_d1.npz | 예 | student_s2.pt | 1200 | 214,425 → 193,535 | uns 31 obs 18 map 15 clo 13 rot 12 aly 6 sch 6 | wps | - / - | O | man_cap 12966, old_stop 7924 |
| drive_sim_x7/data/s6_d2.npz | 예 | student_s6_iter1.pt | 1199 | 209,939 → 191,460 | uns 39 map 16 obs 14 rot 11 clo 7 sch 6 aly 6 | wps | - / - | O | man_cap 1938, old_stop 16541 |
| drive_sim_x7/data/s6_d3.npz | **새로** | student_s6_iter2.pt | 1200 | 194,946 → 188,670 | uns 32 obs 20 map 17 rot 12 sch 7 aly 7 clo 5 | wps | - / - | O | man_cap 932, old_stop 5344 |
| drive_sim_x8/data/s7_d0.npz | 예 | 선생님 | 1000 | 169,461 → 164,856 | clo 25 uns 24 map 17 rot 11 obs 9 aly 8 sch 5 | wps | - / - | O | old_stop 4605 |
| drive_sim_x8/data/s7s0_d1.npz | **새로** | s7s0_iter0.pt | 999 | 154,193 → 148,388 | uns 21 map 20 clo 19 obs 15 rot 11 aly 7 sch 7 | wps | - / - | O | man_cap 1020, old_stop 4785 |
| drive_sim_x8/data/s7s0_d2.npz | **새로** | s7s0_iter1.pt | 1000 | 155,186 → 150,304 | clo 22 uns 19 map 18 obs 15 rot 12 aly 8 sch 5 | wps | - / - | O | old_stop 4882 |
| drive_sim_x8/data/s7s1_d1.npz | 예 | s7s1_iter0.pt | 1000 | 140,031 → 137,481 | map 20 uns 19 obs 18 clo 15 rot 12 sch 8 aly 8 | wps | - / - | O | old_stop 2550 |
| drive_sim_x8/data/s7s1_d2.npz | 예 | s7s1_iter1.pt | 999 | 159,391 → 153,283 | clo 21 uns 20 map 19 obs 18 rot 10 aly 7 sch 5 | wps | - / - | O | man_cap 13, old_stop 6095 |
| drive_sim_x9/data/s8s0_d1.npz | 예 | student_s7.pt | 999 | 157,938 → 152,903 | clo 24 uns 20 map 17 obs 17 rot 11 aly 6 sch 5 | wps | - / - | O | man_cap 42, old_stop 4993 |
| drive_sim_x9/data/s8s1_d1.npz | **새로** | student_s7.pt | 1000 | 158,114 → 153,039 | clo 21 uns 20 map 18 obs 17 rot 12 aly 7 sch 6 | wps | - / - | O | man_cap 42, old_stop 5033 |
| drive_sim_x10/data/c10_d0.npz | 예 | s8s0.pt | 1000 | 156,269 → 150,072 | clo 23 uns 21 obs 18 map 18 rot 9 aly 6 sch 6 | wps | - / O | O | old_stop 6197 |
| drive_sim_x10/data/c10_d1.npz | 예 | s8s0.pt | 1000 | 159,150 → 153,298 | clo 22 uns 20 map 18 obs 16 rot 13 aly 6 sch 5 | wps | - / O | O | old_stop 5852 |
| drive_sim_x10/data/c10_e0.npz | 예 | 선생님 | 500 | 72,721 → 69,916 | clo 100 | wps | - / O | O | old_stop 2805 |
| drive_sim_x11/data/c11_d0.npz | 예 | student_s9.pt | 1000 | 161,109 → 161,101 | uns 22 clo 21 map 18 obs 16 rot 12 sch 6 aly 5 | wps_fix11 | O / - | O | man_cap 8 |
| drive_sim_x11/data/c11_x1.npz | **새로** | student_s9.pt | 1000 | 160,041 → 156,822 | map 35 uns 15 rot 15 clo 10 obs 9 sch 8 aly 8 | wps | - / - | O | old_stop 3219 |
| drive_sim_x11/data/c11_x2.npz | **새로** | 선생님 | 1000 | 171,139 → 167,971 | map 33 uns 15 rot 15 obs 10 clo 10 sch 9 aly 9 | wps | - / - | O | man_cap 474, old_stop 2694 |
| drive_sim_x12/data/c12_d0.npz | 예 | student_s10.pt | 1000 | 161,640 → 161,640 | clo 21 uns 20 map 19 obs 16 rot 11 aly 7 sch 6 | wps_fix11 | O / - | O | - |
| drive_sim_x12/data/c12_u0.npz | 예 | student_s10.pt | 800 | 149,266 → 149,266 | uns 100 | wps_fix11 | O / - | O | - |
| drive_sim_x12/data/c12_u1.npz | 예 | 선생님 | 400 | 75,332 → 75,332 | uns 100 | wps_fix11 | O / - | O | - |
| drive_sim_x13/data/c13_a0.npz | 예 | student_s10.pt | 600 | 114,920 → 114,920 | uns 100 | wps_fix11 | O / - | O | - |
| drive_sim_x13/data/p0_fresh.npz | **새로** | student_s10.pt | 400 | 73,256 → 73,256 | uns 100 | wps_fix11 | O / - | O | - |
| drive_sim_x15/data/h15_a.npz | 예 | student_s10.pt | 400 | 83,749 → 83,749 | clo 100 | wps_fix11 | O / - | O | - |
| drive_sim_x15/data/h15_b.npz | 예 | c14f_s2.pt | 400 | 83,000 → 83,000 | clo 100 | wps_fix11 | O / - | O | - |

합: 41 파일, 표본 8,455,293 → 무게>0 7,737,865

장면 묶음 (무게>0, train+val): map/other 2,701,404, rot/other 771,573, uns/other 1,318,597, clo/turn 319,318, clo/postturn 49,833, clo/other 799,742, aly/other 444,735, sch/other 407,703, obs/other 787,999, uns/aw 80,883, uns/launch 47,374, uns/ovs 2,990, clo/ovs 5,714

- 계열 섞음은 info json 의 `samples_by_src` (3 % 미만 생략). '운전' = 자료를 모을 때 차를 몬 정책 (선생님 = 규칙 기반 전문가).
- 원자료: `logs/inventory.json` (파일별·장면 묶음별 train 표본 수와 무게 합), `logs/inv_raw.json` (npz 키, info).
- 가정: uns 판의 4방향 여부는 판 시드로 다시 계산 (build_uns 의 난수 순서가 x–x15 모두 같음을 확인). 표본 순서가 판 안에서 시간 순인지 확인함 (h15_a, s4_d0: 판이 이어져 있고 연속 표본 사이 이동 ≤ 2 m).
