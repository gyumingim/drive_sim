#!/bin/bash
# s8 (cycle 9): s7 + controller fix (x9 code) + ONE DAgger round collected with the s7 policy under the fixed controller.
# Same training recipe/weights as x8 iter1/iter2 (common_s8.sh W = x8 W). Data: OLD, POST, s7 lineage DAgger (s7s1_d1, s7s1_d2: collected
# by s7s1_iter0 / s7 itself under the x8 controller; labels are plans, valid), own new d1, s7_d0 (recent = new d1 + s7_d0).
# Usage: SEED=0 THREADS=7 PROCS=7 bash run_s8.sh > logs/s8_seedN.txt 2>&1     (DAgger file data/s8sN_d1.npz must exist)
set -u
cd "$(dirname "$0")"
source common_s8.sh
SD=${SEED:?}; T=${THREADS:-7}; P=${PROCS:-7}; TAG=s8s$SD
ts() { date +%T; }
fail() { echo "[$(ts)] FAILED at $1"; exit 1; }
D="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,data/${TAG}_d1.npz,$X8/s7_d0.npz"
for f in ${D//,/ }; do [ -f "$f" ] || fail "missing $f"; done
echo "[$(ts)] $TAG dry (loss shares)"
python train_s.py --data $D --out data/${TAG}_dry.pt --init $X8/student_s7.pt --recent 2 --dry 1 --seed $SD $W > logs/${TAG}_dry.txt 2>&1 || fail dry
grep -E "share|capped|weight 0" logs/${TAG}_dry.txt
echo "[$(ts)] $TAG train (from s7)"
python train_s.py --data $D --out data/${TAG}.pt --init $X8/student_s7.pt --recent 2 \
  --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 22 --threads $T --seed $SD $W > logs/${TAG}_train.txt 2>&1 || fail train
tail -3 logs/${TAG}_train.txt | cut -c1-600
echo "[$(ts)] $TAG gate eval"
NIGHT=1 bash gate_eval9.sh $TAG data/$TAG.pt $P logs || fail gate
echo "[$(ts)] PIPELINE DONE $TAG"
