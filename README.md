# drive_sim

2D 교차로 시뮬레이터에서 **규칙 운전자(선생님)를 따라 하는 신경망 운전자(학생)** 를 만드는 모방학습 실험.
BC(따라 하기)와 DAgger(학생이 몰고 선생님이 고쳐 주기)를 쓴다.

> **현재 공식 모델: `s1`** (2026-12-14). 5,400판 시험에서 요약 점수 97.3 %, 이전 모델 r2 는 95.7 %.

## 폴더

실험을 할 때마다 폴더를 통째로 복사해 새 버전을 만들었다. 각 폴더의 `RESULT.md` 가 결과, `decisions.md` 가 **결과를 보기 전에 적은** 규칙이다.

| 폴더 | 내용 | 결과 |
|---|---|---|
| `drive_sim/` | 처음 버전. 전체 흐름을 이해하기 좋음 | 기준 |
| `drive_sim_x`, `x5`~`x16` | 회전교차로·무신호·장애물·막다른 길 등 상황 추가 | 단계별 개선 |
| `drive_sim_r1` | 모든 자료로 처음부터 학습, 고정 시험지 EVAL-R1 | 불통과 |
| `drive_sim_r2` | 장애물 앞에서 멈춰 있는 문제를 자료로 해결 | 통과 |
| `drive_sim_rl1`, `rl2` | 강화학습 미세조정 | **둘 다 탈락** |
| `drive_sim_e1` | 선생님과 채점 고치기, 새 시험지 EVAL-R2 | 통과 |
| `drive_sim_d1` | 고친 선생님으로 자료 다시 만들기 (s1 의 기준 BASE2) | 기준 |
| `drive_sim_d2` | 여러 후보 궤적·안전 검사 실험 | 결정 기록만 있음 |
| **`drive_sim_s1`** | 신호 Y·5갈래 지도를 학습에 추가 | **채택** |
| `drive_sim_ds1` | 운전과 상관없는 물체에 흔들리는지 시험 | `logs/` 참고 |
| `drive_sim_v1` | 3D 재생 화면, 가상 카메라 | 화면 |
| `drive_vision`, `roadbook` | 카메라 그림으로 인식하기, 도로 그림책 | 보조 |

`drive_sim_*` 점수는 EVAL-R1 과 EVAL-R2 사이에 **서로 비교할 수 없다.** e1 에서 시뮬레이터와 채점이 바뀌었다.

## 보기

```bash
git clone https://github.com/gyumingim/drive_sim.git && cd drive_sim
python -m http.server 8000                   # http://localhost:8000 목록
cd drive_sim_v1/app && python -m http.server 8860 --bind 127.0.0.1   # 3D 재생
```

3D 화면에서 `n`/`p` 로 이전·다음 판을 본다.

## 처음부터 학습해 보기

numpy 와 PyTorch 가 필요하다 (requirements 파일은 아직 없음). 처음 버전이 가장 짧다.

```bash
cd drive_sim
python gen_data.py --episodes 3000 --seed0 0 --out data/train.npz     # 선생님 주행 자료
python train.py --data data/train.npz --out data/student.pt --epochs 10 --minutes 14
python eval.py --ckpt data/student.pt --tag my --n 100                # 같은 시드로 선생님과 비교
```

DAgger 까지 포함한 전체 순서는 `drive_sim/run_r3.sh`.

| 파일 | 역할 |
|---|---|
| `sim.py` | 도로·신호·차·보행자, 규칙 운전자, 공용 제어기 (0.1초 간격) |
| `model.py` | 학생 신경망. 4초 앞까지의 경로를 낸다 |
| `gen_data.py` / `train.py` / `eval.py` | 자료 / 학습 / 평가 |
| `maps.py`, `scen.py` (x 이후) | 여러 도로 모양, 특수 상황 |

## 저장소에 없는 것

모델(`*.pt`)과 학습 자료(`*.npz`, `*.npy`)는 커서 올리지 않았다. **공식 모델 `student_s1.pt` 도 없다.** s1 을 다시 만들려면 e1 → d1 → s1 순서로 자료 생성부터 해야 하고, 순서는 각 폴더의 `pipe_*.sh` 와 `decisions.md` 에 있다.

## 이어서 할 일 ([drive_sim_s1/RESULT.md](drive_sim_s1/RESULT.md))

1. 아직 가장 약한 5갈래 교차로(과실 약 5 %) 원인 분류
2. 좋아진 이유가 새 지도 모양인지 자료 양인지 나누는 대조 실험
3. 시드 31 에서만 생긴 골목 시간초과 10판 확인
4. `FINAL-LOCK` 시험지는 최종 모델에 **딱 한 번만** 쓴다. 미리 돌리지 말 것

새 실험 규칙: 처음 쓰는 시드 구간을 고르고, 통과 기준을 `decisions.md` 에 먼저 적은 뒤, 3개 시드로 학습한다.
