#!/bin/bash
# cyc10 training: ARM=fix|ctl SEED=0|1 [DRY=1] bash run_c10.sh   (start s8s0, data = s8 data + x9 s8s0_d1 + new dual-label c10_dSEED)
# fix: new labels (wps_fix10) on the new file + cusp feature + old cusp-approach labels weight 0;  ctl: same without those.
set -u
cd "$(dirname "$0")"
source common_s8.sh
X9=../drive_sim_x9/data
SD=${SEED:?}; AR=${ARM:?}; T=${THREADS:-8}
TAG=c10${AR:0:1}_s$SD
ts() { date +%T; }
D="$OLD,$POST,$X8/s7s1_d1.npz,$X8/s7s1_d2.npz,$X8/s7_d0.npz,data/c10_e0.npz,$X9/s8s0_d1.npz,data/c10_d$SD.npz"
for f in ${D//,/ }; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
EXTRA=""
[ "$AR" = "fix" ] && EXTRA="--cusp_feat 1 --label_key wps_fix10 --zero_old_cusp 1.7"
if [ "${DRY:-0}" = "1" ]; then
  python train_s.py --data $D --out data/${TAG}_dry.pt --init $X9/s8s0.pt --recent 2 --dry 1 --seed $SD $W $EXTRA > logs/${TAG}_dry.txt 2>&1; echo "dry exit $?"
  grep -E "share|capped|weight 0|near-cusp|label key" logs/${TAG}_dry.txt; exit 0
fi
echo "[$(ts)] $TAG train (from s8s0) $EXTRA"
python train_s.py --data $D --out data/${TAG}.pt --init $X9/s8s0.pt --recent 2 \
  --lr 4e-4 --epochs 3 --max_steps 1200 --minutes 45 --threads $T --seed $SD $W $EXTRA > logs/${TAG}_train.txt 2>&1 || { echo "[$(ts)] FAILED train $TAG"; exit 1; }
tail -3 logs/${TAG}_train.txt | cut -c1-400
echo "[$(ts)] DONE $TAG"
