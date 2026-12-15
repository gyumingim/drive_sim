#!/bin/bash
# Cycle 1: ONE change = one extra DAgger round from r4 on danger-heavy traffic (GEN_PMIX=danger).
# Control arm n1c = identical recipe but normal training mix (separates "danger data" from "one more DAgger round + more steps").
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
WP=$(cat /proc/$$/winpid)
S() { python night/status.py set 1 "$1" "$2" night/cyc1_run.log "$3"; echo "[$(date +%T)] $1"; }
python night/status.py beat $WP &
S "기준선: 진단용 성격 1000 시드" "21:55" "선생님·r3·r4를 시드 500000–500999 에서 평가 (통계 힘 확보)"
python night/night_eval.py --drivers expert,r3=data/student_r3.pt,r4=data/student_r4.pt 2>&1 | grep -E "EVAL|cached|Error|Trace"
S "데이터: 위험 많은 DAgger (r4 운전)" "21:55" "1500 에피소드, 시드 4000000~, 위반차·위험 상황 85%"
GEN_PMIX=danger python gen_g.py --episodes 1500 --seed0 4000000 --policy data/student_r4.pt --out data/n1_d3.npz > night/cyc1_gen_danger.log 2>&1
S "데이터: 대조군 DAgger (보통 교통)" "21:55" "같은 시드, r4 학습 때와 같은 교통 구성"
python gen_g.py --episodes 1500 --seed0 4000000 --policy data/student_r4.pt --out data/n1c_d3.npz > night/cyc1_gen_ctrl.log 2>&1
S "학습: n1 (위험 데이터)" "21:55" "r4 에서 이어 학습, d0+d1+d2+위험 d3, 2700 스텝 (~12분)"
python train_g.py --data data/r4_d0.npz,data/r4_d1.npz,data/r4_d2.npz,data/n1_d3.npz --out data/student_n1.pt --init data/student_r4.pt --lr 5e-4 --epochs 10 --max_steps 2700 --minutes 12.5 > night/cyc1_train_n1.log 2>&1
S "학습: n1c (대조군)" "21:55" "같은 방법, 보통 d3"
python train_g.py --data data/r4_d0.npz,data/r4_d1.npz,data/r4_d2.npz,data/n1c_d3.npz --out data/student_n1c.pt --init data/student_r4.pt --lr 5e-4 --epochs 10 --max_steps 2700 --minutes 12.5 > night/cyc1_train_n1c.log 2>&1
S "평가: n1, n1c" "21:55" "고정 평가 세트 + 진단용 1000"
python night/night_eval.py --drivers n1=data/student_n1.pt,n1c=data/student_n1c.pt 2>&1 | grep -E "EVAL|cached|Error|Trace"
S "끝: 보고서 작성 중" "22:10" "결과표 갱신됨"
echo "[$(date +%T)] CYCLE1 PIPELINE DONE"
