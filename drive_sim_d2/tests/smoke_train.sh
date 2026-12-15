#!/bin/bash
# Phase A CPU smoke: anchors + d2_train BASE / M1 / M1+M3 (30 steps, bs 64, one data file) + BASE == original r2 script (CPU copy).
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 D2_DEVICE=cpu
SH=../drive_sim_r2/logs/shares_r2.json
IDX=$(python -c "import r1data;print(len(r1data.FILES))")
L=logs/smoke_train.txt; : > $L
set -o pipefail
run() { echo "== $1" >> $L; shift; "$@" >> $L 2>&1 || { echo "SMOKE FAILED rc=$?" >> $L; exit 1; }; }
C="--shares $SH --files $IDX --steps 30 --val_every 10 --val_n 2000 --ckpt_every 10 --snap_every 0 --bs 64 --ref= --resume 0 --seed 1 --max_share 101"
run anchors python d2_anchors.py --shares $SH --K 16 --files $IDX --out data/_smoke_anchors.json --n 20000
run base python d2_train.py $C --out data/_smoke_base.pt
run orig python _orig_r2_cpu.py $C --out data/_smoke_orig.pt
run mm python d2_train.py $C --out data/_smoke_mm.pt --mm 16 --anchors data/_smoke_anchors.json
run mm_m3 python d2_train.py $C --out data/_smoke_mm3.pt --mm 16 --anchors data/_smoke_anchors.json --m3_col 0.1 --m3_off 0.05
python - >> $L 2>&1 <<'PY'
import json
a = json.load(open('data/_smoke_base_log.json')); b = json.load(open('data/_smoke_orig_log.json'))
la = [v['train_loss'] for v in a['vals']]; lb = [v['train_loss'] for v in b['vals']]
va = [v['val_loss'] for v in a['vals']]; vb = [v['val_loss'] for v in b['vals']]
print('BASE_vs_ORIG train', la, lb, 'val', va, vb, 'IDENTICAL' if la == lb and va == vb else 'DIFFERENT')
m = json.load(open('data/_smoke_mm3_log.json')); print('MM3 vals', json.dumps([{k: v[k] for k in ('step', 'train_loss', 'm3_col_pen', 'm3_off_pen', 'val_loss', 'val_mode_acc', 'val_winner_ade', 'val_ade')} for v in m['vals']]))
PY
echo SMOKE DONE >> $L
