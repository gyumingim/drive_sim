#!/bin/bash
# s5 (night cycle 6): uns stop-sign focus + loss-share safeguards (cyc4_diag.md 3, rank 1). Code = drive_sim_x5 + train_s.py:
#   --w_cap 8 (no x40 products), --man_cap 60 per episode, --stop_weight 6 (uns stop-hold labels), expected loss-share table
#   printed before training, abort if clo > 40 % or uns < 4 %. Detour lane tokens kept (x5 scen.py).
# Rounds: DAgger 1200 eps driven by the current policy (FAMS uns-heavy) -> train 1500 steps -> gate eval. Round 2 only if
# it can START before 05:30 (no training after 05:30). Init = B (best model after the cycle-5 gate).
# Usage (from drive_sim_x6/): INIT=<B ckpt> ETA=hh:mm ROUNDS=2 PROCS=12 THREADS=8 bash run_s5.sh > data/s5_pipeline.txt 2>&1
set -e
cd "$(dirname "$0")"
P=${PROCS:-12}; T=${THREADS:-8}; ROUNDS=${ROUNDS:-2}
INIT=${INIT:?set INIT to B}
R4D=../drive_sim/data; XD=../drive_sim_x/data; X5=../drive_sim_x5/data
OLD="$R4D/r4_d0.npz,$R4D/r4_d1.npz,$R4D/r4_d2.npz,$XD/s1_d0.npz,$XD/s1_d1.npz,$XD/s1_d2.npz,$XD/s2_d0.npz,$XD/s2_d1.npz,$XD/s2_d2.npz,$XD/s3_d0.npz,$XD/s3_d1.npz,$XD/s3_d2.npz,$X5/s4_d0.npz,$X5/s4_d1.npz,$X5/s4_d2.npz"
FAMS=uns,uns,uns,rot,obs,obs,clo,aly,sch
LOG=../drive_sim_x6/data/s5_pipeline.txt
W="--borrow_weight 6 --man_weight 8 --recent 1 --recent_frac 0.5 --threads $T --drop_old_src obs --old_files 9 --drop_old_man 12 --w_cap 8 --man_cap 60 --stop_weight 6 --max_clo_share 40 --min_uns_share 4"
ts() { date +%T; }
st() { (cd ../drive_sim && python night/status.py set 6 "$1" "$2" "$LOG" "$3") || true; }
fail() { st "실패: $1" "--:--" "로그 확인"; echo "[$(ts)] FAILED at $1"; exit 1; }
for f in ${OLD//,/ } $INIT; do [ -f "$f" ] || fail "missing $f"; done
DATA=$OLD; POL=$INIT; PREV=$INIT
for r in $(seq 1 $ROUNDS); do
  now=$(date +%H%M); if [ $r -gt 1 ] && [ $((10#$now)) -ge 520 ]; then echo "[$(ts)] round $r skipped (training would start after 05:30)"; break; fi
  st "s5 DAgger $r 수집 (uns 중심)" "$ETA" "1200 판, 운전 = $(basename $POL)"
  echo "[$(ts)] DAgger $r"; python gen_s.py --episodes 1200 --seed0 $((20000000 + 1000000 * r)) --map_frac 0.15 --fams $FAMS --policy $POL --procs $P --out data/s5_d$r.npz > data/s5_d${r}_log.txt 2>&1 || fail D$r
  python -c "import json; d=json.load(open('data/s5_d${r}_info.json')); print('man share', round(100*d['man_samples']/d['samples'],1), '%')"
  DATA=$DATA,data/s5_d$r.npz
  now=$(date +%H%M); [ $((10#$now)) -ge 530 ] && { echo "[$(ts)] no training after 05:30"; break; }
  st "s5 iter$r 학습 (~10 분)" "$ETA" "1500 steps, 가중치 상한 8, 일시정지 x6"
  echo "[$(ts)] iter$r train"; python train_s.py --data $DATA --out data/student_s5_iter$r.pt --init $PREV --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 12 $W > data/s5_iter${r}_train.txt 2>&1 || { grep -E "ABORT" data/s5_iter${r}_train.txt; fail iter$r; }
  grep -E "share|cap|stop-hold|init" data/s5_iter${r}_train.txt; tail -1 data/s5_iter${r}_train.txt | cut -c1-300
  st "s5 iter$r 관문 평가" "$ETA" "dev 900050 + uns 900000 + 고정 세트"
  bash gate_eval.sh s5_iter$r data/student_s5_iter$r.pt $P
  POL=data/student_s5_iter$r.pt; PREV=data/student_s5_iter$r.pt
done
st "s5 끝 (관문 판정 대기)" "--:--" "drive_sim_x6/data/eval_s/s5_iter*.json"
echo "[$(ts)] PIPELINE DONE"
