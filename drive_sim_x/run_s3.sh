#!/bin/bash
# s3 (night cycle 4): obstacle only. build_obs now adds the detour path as 10 m type-1 lane chunks (route mask switches to them
# once the ego takes the bypass). Old obstacle samples (r4/s1/s2 files, stale lane tables) get weight 0. Everything else = s2
# recipe (FAMS, weights 6/8, recent 0.5, steps, lr), init s2, seeds 13/14/15e6.
# Usage (from drive_sim_x/): PROCS=12 bash run_s3.sh > data/s3_pipeline.txt 2>&1
set -e
cd "$(dirname "$0")"
P=${PROCS:-12}
T=${THREADS:-8}
R4D=../drive_sim/data
OLD="$R4D/r4_d0.npz,$R4D/r4_d1.npz,$R4D/r4_d2.npz,data/s1_d0.npz,data/s1_d1.npz,data/s1_d2.npz,data/s2_d0.npz,data/s2_d1.npz,data/s2_d2.npz"
FAMS=rot,uns,obs,obs,obs,clo,clo,clo,aly,sch
LOG=../drive_sim_x/data/s3_pipeline.txt
W="--borrow_weight 6 --man_weight 8 --recent 1 --recent_frac 0.5 --threads $T --drop_old_src obs --old_files 9"
ts() { date +%T; }
st() { (cd ../drive_sim && python night/status.py set 4 "$1" "$2" "$LOG" "$3") || true; }
show() { grep -E "EVAL|Error|Trace|SKIPPED" || true; }
fail() { st "실패: $1" "--:--" "로그 확인"; echo "[$(ts)] FAILED at $1"; exit 1; }

st "s3 D0 전문가 데이터 (2500 판)" "$ETA" "맵 25%, 장애물·막다른 길 많이"
[ -f data/s3_d0.npz ] && echo "[$(ts)] D0 exists, reused" || { echo "[$(ts)] D0 expert data"; python gen_s.py --episodes 2500 --seed0 13000000 --map_frac 0.25 --fams $FAMS --procs $P --out data/s3_d0.npz > data/s3_d0_log.txt 2>&1 || fail D0; }
grep SKIPPED data/s3_d0_log.txt | head -5 || true
st "s3 iter0 학습 (~22 분)" "$ETA" "s1 에서 시작, 3200 steps"
echo "[$(ts)] iter0 train"; python train_s.py --data $OLD,data/s3_d0.npz --out data/student_s3_iter0.pt --init data/student_s2.pt --lr 5e-4 --epochs 4 --max_steps 3200 --minutes 25 $W > data/s3_iter0_train.txt 2>&1 || fail iter0
grep -E "lane-borrow|new-data" data/s3_iter0_train.txt; tail -2 data/s3_iter0_train.txt
python scen_eval.py --student data/student_s3_iter0.pt --name s3_iter0 --suite scen --procs $P 2>&1 | show

st "s3 DAgger 1 수집" "$ETA" "1200 판, 학생 운전"
echo "[$(ts)] DAgger 1"; python gen_s.py --episodes 1200 --seed0 14000000 --map_frac 0.25 --fams $FAMS --policy data/student_s3_iter0.pt --procs $P --out data/s3_d1.npz > data/s3_d1_log.txt 2>&1 || fail D1
st "s3 iter1 학습 (~10 분)" "$ETA" "1500 steps, 새 자료 50%"
echo "[$(ts)] iter1 train"; python train_s.py --data $OLD,data/s3_d0.npz,data/s3_d1.npz --out data/student_s3_iter1.pt --init data/student_s3_iter0.pt --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 12 $W > data/s3_iter1_train.txt 2>&1 || fail iter1
grep -E "new-data" data/s3_iter1_train.txt; tail -2 data/s3_iter1_train.txt
python scen_eval.py --student data/student_s3_iter1.pt --name s3_iter1 --suite scen --procs $P 2>&1 | show

st "s3 DAgger 2 수집" "$ETA" "1200 판, 학생 운전"
echo "[$(ts)] DAgger 2"; python gen_s.py --episodes 1200 --seed0 15000000 --map_frac 0.25 --fams $FAMS --policy data/student_s3_iter1.pt --procs $P --out data/s3_d2.npz > data/s3_d2_log.txt 2>&1 || fail D2
st "s3 iter2 학습 (~10 분)" "$ETA" "1500 steps, 새 자료 50%"
echo "[$(ts)] iter2 train"; python train_s.py --data $OLD,data/s3_d0.npz,data/s3_d1.npz,data/s3_d2.npz --out data/student_s3_iter2.pt --init data/student_s3_iter1.pt --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 12 $W > data/s3_iter2_train.txt 2>&1 || fail iter2
grep -E "new-data" data/s3_iter2_train.txt; tail -2 data/s3_iter2_train.txt
cp data/student_s3_iter2.pt data/student_s3.pt

st "s3 최종 평가" "$ETA" "s1·s2 같은 시드 (시나리오 900050.., 고정 세트, persbig)"
echo "[$(ts)] final eval"
python scen_eval.py --student data/student_s3.pt --name s3 --suite scen --scen_seed0 900050 --procs $P 2>&1 | show
python scen_eval.py --student data/student_s3.pt --name s3 --suite night --night_sets orig,tee,skew,narrow,double,curve,pers,persbig --procs $P 2>&1 | show
echo "[$(ts)] s2 on the new obstacle maps (obs lane tokens changed; other families identical)"
python scen_eval.py --student data/student_s2.pt --name s2_obsmap --suite scen --scen_seed0 900050 --procs $P 2>&1 | show
st "s3 끝" "--:--" "data/eval_s/s3.json"
echo "[$(ts)] PIPELINE DONE"
