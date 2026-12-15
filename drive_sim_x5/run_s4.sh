#!/bin/bash
# s4 (night cycle 5): turn-around. Code changes in drive_sim_x5 (vs drive_sim_x):
#  - scen.plan_turnaround recovers from poses already inside the curb margin (moves that do not reduce clearance are allowed),
#    first arc direction selectable, no arcs when already turned (only the join).
#  - segment progression moved to the navigation layer (scen.man_progress, called from SWorld._nav whoever drives):
#    relaxed hand-off (rem < 0.6 m and |v| < 0.12 for 0.5 s), 2 s stall watchdog, replan from the actual pose, no dwell.
#  - expert labels stop at the cusp of the current segment (no folding into the next one).
#  - ego token +7 nav dims (scen.man_nav: gear fwd/rev, segment end pose, remaining m; zero outside man mode).
#    Warm start from INIT: the 7 new input columns are zero -> identical output until trained.
#  - all man==1 samples of older files get weight 0 (old labels: no recovery, dwell, folded cusps; DAgger ones partly corrupted).
# Usage (from drive_sim_x5/): INIT=../drive_sim_x/data/student_s2.pt ETA=hh:mm PROCS=12 THREADS=8 bash run_s4.sh > data/s4_pipeline.txt 2>&1
set -e
cd "$(dirname "$0")"
P=${PROCS:-12}
T=${THREADS:-8}
INIT=${INIT:?set INIT to the current best student}
R4D=../drive_sim/data
XD=../drive_sim_x/data
OLD="$R4D/r4_d0.npz,$R4D/r4_d1.npz,$R4D/r4_d2.npz,$XD/s1_d0.npz,$XD/s1_d1.npz,$XD/s1_d2.npz,$XD/s2_d0.npz,$XD/s2_d1.npz,$XD/s2_d2.npz,$XD/s3_d0.npz,$XD/s3_d1.npz,$XD/s3_d2.npz"
FAMS=rot,uns,obs,obs,clo,clo,clo,clo,aly,sch
LOG=../drive_sim_x5/data/s4_pipeline.txt
W="--borrow_weight 6 --man_weight 8 --recent 1 --recent_frac 0.5 --threads $T --drop_old_src obs --old_files 9 --drop_old_man 12"
ts() { date +%T; }
st() { (cd ../drive_sim && python night/status.py set 5 "$1" "$2" "$LOG" "$3") || true; }
show() { grep -E "EVAL|Error|Trace|SKIPPED" || true; }
fail() { st "실패: $1" "--:--" "로그 확인"; echo "[$(ts)] FAILED at $1"; exit 1; }
for f in ${OLD//,/ } $INIT; do [ -f "$f" ] || fail "missing $f"; done

st "s4 D0 전문가 데이터 (2500 판)" "$ETA" "방향 전환 계획기 수정 + nav 토큰, 막다른 길 많이"
[ -f data/s4_d0.npz ] && echo "[$(ts)] D0 exists, reused" || { echo "[$(ts)] D0 expert data"; python gen_s.py --episodes 2500 --seed0 17000000 --map_frac 0.25 --fams $FAMS --procs $P --out data/s4_d0.npz > data/s4_d0_log.txt 2>&1 || fail D0; }
grep SKIPPED data/s4_d0_log.txt | head -5 || true
st "s4 iter0 학습 (~22 분)" "$ETA" "최고 모델에서 시작 (nav 열 0), 3200 steps"
echo "[$(ts)] iter0 train"; python train_s.py --data $OLD,data/s4_d0.npz --out data/student_s4_iter0.pt --init $INIT --lr 5e-4 --epochs 4 --max_steps 3200 --minutes 25 $W > data/s4_iter0_train.txt 2>&1 || fail iter0
grep -E "weight 0|new-data|init" data/s4_iter0_train.txt; tail -2 data/s4_iter0_train.txt
python scen_eval.py --student data/student_s4_iter0.pt --name s4_iter0 --suite scen --procs $P 2>&1 | show

st "s4 DAgger 1 수집" "$ETA" "1200 판, 학생 운전"
echo "[$(ts)] DAgger 1"; python gen_s.py --episodes 1200 --seed0 18000000 --map_frac 0.25 --fams $FAMS --policy data/student_s4_iter0.pt --procs $P --out data/s4_d1.npz > data/s4_d1_log.txt 2>&1 || fail D1
st "s4 iter1 학습 (~10 분)" "$ETA" "1500 steps, 새 자료 50%"
echo "[$(ts)] iter1 train"; python train_s.py --data $OLD,data/s4_d0.npz,data/s4_d1.npz --out data/student_s4_iter1.pt --init data/student_s4_iter0.pt --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 12 $W > data/s4_iter1_train.txt 2>&1 || fail iter1
tail -2 data/s4_iter1_train.txt
python scen_eval.py --student data/student_s4_iter1.pt --name s4_iter1 --suite scen --procs $P 2>&1 | show

st "s4 DAgger 2 수집" "$ETA" "1200 판, 학생 운전"
echo "[$(ts)] DAgger 2"; python gen_s.py --episodes 1200 --seed0 19000000 --map_frac 0.25 --fams $FAMS --policy data/student_s4_iter1.pt --procs $P --out data/s4_d2.npz > data/s4_d2_log.txt 2>&1 || fail D2
st "s4 iter2 학습 (~10 분)" "$ETA" "1500 steps, 새 자료 50%"
echo "[$(ts)] iter2 train"; python train_s.py --data $OLD,data/s4_d0.npz,data/s4_d1.npz,data/s4_d2.npz --out data/student_s4_iter2.pt --init data/student_s4_iter1.pt --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 12 $W > data/s4_iter2_train.txt 2>&1 || fail iter2
tail -2 data/s4_iter2_train.txt
cp data/student_s4_iter2.pt data/student_s4.pt

st "s4 최종 평가" "$ETA" "개발 시드 900050.., 고정 세트, persbig + 시작 모델 대조"
echo "[$(ts)] final eval"
python scen_eval.py --student data/student_s4.pt --name s4 --suite scen --scen_seed0 900050 --procs $P 2>&1 | show
python scen_eval.py --student data/student_s4.pt --name s4 --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P 2>&1 | show
echo "[$(ts)] control: the init model under the x5 code (should equal its drive_sim_x scores; nav=0 for it)"
python scen_eval.py --student $INIT --name init_x5 --suite scen --scen_seed0 900050 --procs $P 2>&1 | show
st "s4 끝" "--:--" "drive_sim_x5/data/eval_s/s4.json"
echo "[$(ts)] PIPELINE DONE"
