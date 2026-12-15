# 원인별: 고치기 전 실패 판이 고친 뒤 어떻게 됐나

| 시험 | 원인 | 판 | 고친 뒤 결과 |
|---|---|---|---|
| evalr1 | npc_gridlock | 88 | timeout 62, ok 25, fault 1 |
| evalr1 | time_budget | 50 | ok 25, timeout 25 |
| evalr1 | deadlock_mutual_yield | 42 | ok 39, fault 2, timeout 1 |
| evalr1 | sim_ped_squeeze | 38 | ok 32, unavoid 5, timeout 1 |
| evalr1 | y5_no_yield_rule | 29 | ok 25, timeout 4 |
| evalr1 | rude_violator | 6 | fault 6 |
| evalr1 | ped_wait | 5 | timeout 3, ok 2 |
| evalr1 | zone_multi | 4 | timeout 3, ok 1 |
| evalr1 | hit_while_stopped | 3 | ok 2, unavoid 1 |
| evalr1 | vis_wait | 3 | ok 3 |
| evalr1 | gap_or_contact_other | 3 | fault 3 |
| evalr1 | equal_prio_stop_rule | 3 | ok 3 |
| evalr1 | maneuver_stuck | 1 | timeout 1 |
| int2 | npc_gridlock | 96 | timeout 48, ok 48 |
| int2 | sim_ped_squeeze | 64 | ok 53, timeout 10, unavoid 1 |
| int2 | deadlock_mutual_yield | 21 | ok 12, timeout 5, fault 4 |
| int2 | zone_multi | 8 | timeout 4, ok 4 |
| int2 | time_budget | 8 | ok 5, timeout 3 |
| int2 | y5_no_yield_rule | 8 | ok 7, red 1 |
| int2 | gap_or_contact_other | 4 | ok 3, fault 1 |
| int2 | hit_while_stopped | 2 | ok 2 |
| int2 | ped_wait | 2 | ok 2 |
| int2 | equal_prio_stop_rule | 1 | ok 1 |

## 고치기 전엔 성공, 고친 뒤 실패 (새로 생긴 실패)

- evalr1 rot fault: 1
- evalr1 uns timeout: 6
- evalr1 uns unavoid: 1
- evalr1 unseen fault: 1
- evalr1 unseen timeout: 3
- evalr1 unseen unavoid: 1
- int2 uns timeout: 6
- int2 uns unavoid: 6
- int2 y5 fault: 1
- int2 y5 red: 1
