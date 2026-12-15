#!/bin/bash
# cyc12 training: ARM=ctl|data SEED=0|1|2 [DRY=1] [THREADS=2] [MIN=60] bash run_c12.sh   (warm start s10, labels wps_fix11 + zero_old_stop as s10)
set -u
cd "$(dirname "$0")"
source common_s8.sh
X9=../drive_sim_x9/data; X10=../drive_sim_x10/data; X11=../drive_sim_x11/data
SD=${SEED:?}; AR=${ARM:?}; T=${THREADS:-2}
TAG=c12${AR:0:1}_s$SD
ts() { date +%T; }
BASE="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,$X8/s7_d0.npz,$X10/c10_e0.npz,$X9/s8s0_d1.npz,$X10/c10_d0.npz,$X10/c10_d1.npz,$X11/c11_d0.npz,data/c12_d0.npz"
REC=2; D=$BASE
[ "$AR" = "data" ] && { D="$BASE,data/c12_u0.npz,data/c12_u1.npz"; REC=4; }
EXTRA="--label_key wps_fix11 --zero_old_stop 1"
for f in ${D//,/ }; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "${DRY:-0}" = "1" ]; then
  python train_s.py --data $D --out data/${TAG}_dry.pt --init data/student_s10.pt --recent $REC --dry 1 --seed $SD $W $EXTRA > logs/${TAG}_dry.txt 2>&1; echo "dry exit $?"
  grep -E "share|capped|weight 0|zero_old|samples train|ABORT" logs/${TAG}_dry.txt; exit 0
fi
echo "[$(ts)] $TAG train (from s10) recent $REC $EXTRA"
python train_s.py --data $D --out data/${TAG}.pt --init data/student_s10.pt --recent $REC \
  --lr 4e-4 --epochs 3 --max_steps ${STEPS:-1000} --minutes ${MIN:-60} --threads $T --seed $SD $W $EXTRA > logs/${TAG}_train.txt 2>&1 || { echo "[$(ts)] FAILED train $TAG"; exit 1; }
tail -3 logs/${TAG}_train.txt | cut -c1-400
echo "[$(ts)] DONE $TAG"
