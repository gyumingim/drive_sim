#!/bin/bash
# cyc14 training (decisions.md): ARM=R|B|F|G SEED=0|1|2 [DRY=1] [THREADS=6] [MIN=45] [STEPS=1000] [SRC_MULT=...] bash run_c14.sh
#  R = exact cyc12 control recipe (run_c12.sh ARM=ctl: recent 2 = c11_d0,c12_d0; lr 4e-4; no src_mult)
#  B = cyc13 control recipe without the stopage feature (TA_RECENT order, recent 5 = c10_e0,c12_d0,c12_u0,c12_u1,c13_a0; lr 2e-4; src_mult from env)
#  F = B with c11_d0 moved into the recent set (recent 6); src_mult from env (tuned on dry runs to match B family shares)
#  G = B + new perturbed recovery data g14_c/g14_u/g14_a in the recent set (recent 8); src_mult from env
set -u
cd "$(dirname "$0")"
source common_s8.sh
X9=../drive_sim_x9/data; X10=../drive_sim_x10/data; X11=../drive_sim_x11/data; X12=../drive_sim_x12/data; X13=../drive_sim_x13/data
SD=${SEED:?}; AR=${ARM:?}; T=${THREADS:-6}
TAG=c14${AR,,}_s$SD
ts() { date +%T; }
PRE="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,$X8/s7_d0.npz,$X9/s8s0_d1.npz,$X10/c10_d0.npz,$X10/c10_d1.npz"
LR=2e-4
case $AR in
  R) D="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,$X8/s7_d0.npz,$X10/c10_e0.npz,$X9/s8s0_d1.npz,$X10/c10_d0.npz,$X10/c10_d1.npz,$X11/c11_d0.npz,$X12/c12_d0.npz"; REC=2; LR=4e-4; SRC_MULT="" ;;
  B) D="$PRE,$X11/c11_d0.npz,$X10/c10_e0.npz,$X12/c12_d0.npz,$X12/c12_u0.npz,$X12/c12_u1.npz,$X13/c13_a0.npz"; REC=5 ;;
  F) D="$PRE,$X11/c11_d0.npz,$X10/c10_e0.npz,$X12/c12_d0.npz,$X12/c12_u0.npz,$X12/c12_u1.npz,$X13/c13_a0.npz"; REC=6 ;;
  G) D="$PRE,$X11/c11_d0.npz,$X10/c10_e0.npz,$X12/c12_d0.npz,$X12/c12_u0.npz,$X12/c12_u1.npz,$X13/c13_a0.npz,data/g14_c.npz,data/g14_u.npz,data/g14_a.npz"; REC=8 ;;
  *) echo "bad ARM"; exit 1 ;;
esac
EXTRA="--label_key wps_fix11 --zero_old_stop 1 ${SRC_MULT:+--src_mult $SRC_MULT}"
for f in ${D//,/ }; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "${DRY:-0}" = "1" ]; then
  python train_s.py --data $D --out data/${TAG}_dry.pt --init data/student_s10.pt --recent $REC --dry 1 --seed $SD $W $EXTRA > logs/${TAG}_dry${DRYTAG:-}.txt 2>&1; echo "dry exit $?"
  grep -E "share|capped|src_mult|samples train|ABORT" logs/${TAG}_dry${DRYTAG:-}.txt | cut -c1-2000; exit 0
fi
echo "[$(ts)] $TAG train (from s10) recent $REC lr $LR $EXTRA"
python train_s.py --data $D --out data/${TAG}.pt --init data/student_s10.pt --recent $REC \
  --lr $LR --epochs 3 --max_steps ${STEPS:-1000} --minutes ${MIN:-45} --threads $T --seed $SD $W $EXTRA > logs/${TAG}_train.txt 2>&1 || { echo "[$(ts)] FAILED train $TAG"; exit 1; }
tail -3 logs/${TAG}_train.txt | cut -c1-400
echo "[$(ts)] DONE $TAG"
