#!/bin/bash
# s1 (night cycle 2): scenario-interface student (Student(scen=True)).
# Data: r4's d0-d2 (procedural maps + personalities, converted on load: no objects) + new gen_s data
#       (30% procedural maps, 70% the 6 special-situation families, training params only). New seeds 5e6/6e6/7e6
#       (r4 used 1e6/2e6/3e6 -> same seed = identical episode, so they are avoided).
# Warm start from r4 (shape-matched; ego layer column-copied; obj embedding new).
# Schedule: iter0 OneCycle 6000 steps (~35 min at the measured 170 steps/min, hard cap 40 min); DAgger x2: 2000 steps (~12 min, cap 15).
# Eval: dev scenario seeds 900000.. after every iter, pers300 regression after iter0, final = untouched scenario seeds 900050..
#       + fixed night suite (orig 100, 5 maps x 50, pers 300; paired vs r4).
# Usage (from drive_sim_x/):  PROCS=12 bash run_s1.sh > data/s1_pipeline.txt 2>&1
set -e
cd "$(dirname "$0")"
P=${PROCS:-12}
T=${THREADS:-8}
R4D=../drive_sim/data
R4="$R4D/r4_d0.npz,$R4D/r4_d1.npz,$R4D/r4_d2.npz"
LOG=../drive_sim_x/data/s1_pipeline.txt
ts() { date +%T; }
st() { (cd ../drive_sim && python night/status.py set 2 "$1" "$2" "$LOG" "$3") || true; }
show() { grep -E "EVAL|Error|Trace|SKIPPED" || true; }
fail() { st "실패: $1" "--:--" "로그 확인"; echo "[$(ts)] FAILED at $1"; exit 1; }

st "s1 기준선 평가" "$ETA" "전문가·r4 시작점 (시나리오 dev)"
echo "[$(ts)] ref: r4 warm start (untrained new layers) on dev scenario seeds"
python -c "import torch, model, student_s; n = model.Student(**student_s.CFG); i = student_s.warm_start(n, 'data/student_r4.pt'); torch.save(dict(state=n.state_dict(), cfg=student_s.CFG, init=i), 'data/student_s1_warm0.pt')"
python scen_eval.py --student data/student_s1_warm0.pt --name s1_warm0 --suite scen --procs $P 2>&1 | show

st "s1 D0 전문가 데이터 (3000 판)" "$ETA" "맵 30% + 시나리오 70%"
echo "[$(ts)] D0 expert data"; python gen_s.py --episodes 3000 --seed0 5000000 --map_frac 0.3 --procs $P --out data/s1_d0.npz > data/s1_d0_log.txt 2>&1 || fail D0
grep SKIPPED data/s1_d0_log.txt | head -5 || true
st "s1 iter0 학습 (~35 분)" "$ETA" "r4 데이터 + s1_d0, 6000 steps"
echo "[$(ts)] iter0 train"; python train_s.py --data $R4,data/s1_d0.npz --out data/student_s1_iter0.pt --init data/student_r4.pt --lr 7e-4 --epochs 8 --max_steps 6000 --minutes 40 --threads $T > data/s1_iter0_train.txt 2>&1 || fail iter0
tail -3 data/s1_iter0_train.txt
st "s1 iter0 평가" "$ETA" "시나리오 dev + 성격 300 회귀"
python scen_eval.py --student data/student_s1_iter0.pt --name s1_iter0 --suite scen --procs $P 2>&1 | show
python scen_eval.py --student data/student_s1_iter0.pt --name s1_iter0 --suite night --night_sets pers --procs $P 2>&1 | show

st "s1 DAgger 1 수집" "$ETA" "1500 판, 학생 운전"
echo "[$(ts)] DAgger 1 rollouts"; python gen_s.py --episodes 1500 --seed0 6000000 --map_frac 0.3 --policy data/student_s1_iter0.pt --procs $P --out data/s1_d1.npz > data/s1_d1_log.txt 2>&1 || fail D1
st "s1 iter1 학습 (~12 분)" "$ETA" "2000 steps"
echo "[$(ts)] iter1 train"; python train_s.py --data $R4,data/s1_d0.npz,data/s1_d1.npz --out data/student_s1_iter1.pt --init data/student_s1_iter0.pt --lr 5e-4 --epochs 3 --max_steps 2000 --minutes 15 --threads $T > data/s1_iter1_train.txt 2>&1 || fail iter1
tail -3 data/s1_iter1_train.txt
python scen_eval.py --student data/student_s1_iter1.pt --name s1_iter1 --suite scen --procs $P 2>&1 | show

st "s1 DAgger 2 수집" "$ETA" "1500 판, 학생 운전"
echo "[$(ts)] DAgger 2 rollouts"; python gen_s.py --episodes 1500 --seed0 7000000 --map_frac 0.3 --policy data/student_s1_iter1.pt --procs $P --out data/s1_d2.npz > data/s1_d2_log.txt 2>&1 || fail D2
st "s1 iter2 학습 (~12 분)" "$ETA" "2000 steps"
echo "[$(ts)] iter2 train"; python train_s.py --data $R4,data/s1_d0.npz,data/s1_d1.npz,data/s1_d2.npz --out data/student_s1_iter2.pt --init data/student_s1_iter1.pt --lr 5e-4 --epochs 3 --max_steps 2000 --minutes 15 --threads $T > data/s1_iter2_train.txt 2>&1 || fail iter2
tail -3 data/s1_iter2_train.txt
cp data/student_s1_iter2.pt data/student_s1.pt

st "s1 최종 평가" "$ETA" "시나리오 시험 900050.. + 고정 세트 (r4 와 짝 비교)"
echo "[$(ts)] final eval"
python scen_eval.py --student data/student_s1.pt --name s1 --suite scen --scen_seed0 900050 --procs $P 2>&1 | show
python scen_eval.py --student data/student_s1.pt --name s1 --suite night --procs $P 2>&1 | show
st "s1 끝" "--:--" "data/eval_s/s1.json"
echo "[$(ts)] PIPELINE DONE"
