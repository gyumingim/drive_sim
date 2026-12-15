#!/bin/bash
# cyc13 training: ARM=ctl|feat SEED=0|1|2 [DRY=1] [THREADS=6] [MIN=45] [STEPS=1000] bash run_c13.sh  (warm start s10, labels wps_fix11 + zero_old_stop as s10, lr 2e-4)
# ctl = --stopage 1 --stopage_zero 1 (feature fed as 0), feat = --stopage 1. Same data, same weights, same steps.
set -u
cd "$(dirname "$0")"
source common_s8.sh
X9=../drive_sim_x9/data; X10=../drive_sim_x10/data; X11=../drive_sim_x11/data; X12=../drive_sim_x12/data
SD=${SEED:?}; AR=${ARM:?}; T=${THREADS:-6}
TAG=c13${AR:0:1}_s$SD
ts() { date +%T; }
if [ "${TA_RECENT:-0}" = "1" ]; then   # existing expert turnaround file c10_e0 moved into the new-data pool (pins clo / turnaround shares)
  D="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,$X8/s7_d0.npz,$X9/s8s0_d1.npz,$X10/c10_d0.npz,$X10/c10_d1.npz,$X11/c11_d0.npz,$X10/c10_e0.npz,$X12/c12_d0.npz,$X12/c12_u0.npz,$X12/c12_u1.npz,data/c13_a0.npz"; REC=${REC:-5}
else
  D="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,$X8/s7_d0.npz,$X10/c10_e0.npz,$X9/s8s0_d1.npz,$X10/c10_d0.npz,$X10/c10_d1.npz,$X11/c11_d0.npz,$X12/c12_d0.npz,$X12/c12_u0.npz,$X12/c12_u1.npz,data/c13_a0.npz"; REC=${REC:-4}
fi
EXTRA="--label_key wps_fix11 --zero_old_stop 1 --stopage 1 ${SRC_MULT:+--src_mult $SRC_MULT}"
[ "$AR" = "ctl" ] && EXTRA="$EXTRA --stopage_zero 1"
for f in ${D//,/ }; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "${DRY:-0}" = "1" ]; then
  python train_s.py --data $D --out data/${TAG}_dry.pt --init data/student_s10.pt --recent $REC --dry 1 --seed $SD $W $EXTRA > logs/${TAG}_dry${DRYTAG:-}.txt 2>&1; echo "dry exit $?"
  grep -E "share|capped|src_mult|zero_old|samples train|ABORT" logs/${TAG}_dry${DRYTAG:-}.txt; exit 0
fi
echo "[$(ts)] $TAG train (from s10) recent $REC $EXTRA"
python train_s.py --data $D --out data/${TAG}.pt --init data/student_s10.pt --recent $REC \
  --lr 2e-4 --epochs 3 --max_steps ${STEPS:-1000} --minutes ${MIN:-45} --threads $T --seed $SD $W $EXTRA > logs/${TAG}_train.txt 2>&1 || { echo "[$(ts)] FAILED train $TAG"; exit 1; }
tail -3 logs/${TAG}_train.txt | cut -c1-400
echo "[$(ts)] DONE $TAG"
