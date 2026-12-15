#!/bin/bash
# s7 (cycle 8): s2 + nav token (7) + stop-done bit (1) + aux maneuver-phase head (8 classes, CE weight 0.2), turn-around labels
# only from the FIXED planner (s4+ files; s1-s3 man samples weight 0), total weight product capped at x6, man cap 150/episode,
# family loss share abort > 35 %. Data: old files + post-fix files + s7_d0 (expert, clo-heavy) + own DAgger rounds.
# Usage: SEED=0 PROCS=7 THREADS=7 bash run_s7.sh > logs/s7_seedN.txt 2>&1     (from drive_sim_x8/)
set -u
cd "$(dirname "$0")"
source common_s7.sh
SD=${SEED:?}; P=${PROCS:-7}; T=${THREADS:-7}; TAG=s7s$SD
ts() { date +%T; }
fail() { echo "[$(ts)] FAILED at $1"; exit 1; }
for f in ${OLD//,/ } ${POST//,/ } data/s7_d0.npz; do [ -f "$f" ] || fail "missing $f"; done
echo "[$(ts)] $TAG iter0 train (from s2)"
python train_s.py --data $OLD,$POST,data/s7_d0.npz --out data/${TAG}_iter0.pt --init ../drive_sim_x/data/student_s2.pt --recent 1 \
  --lr 5e-4 --epochs 4 --max_steps 2500 --minutes 25 --threads $T --seed $SD $W > logs/${TAG}_iter0_train.txt 2>&1 || fail iter0
grep -E "share|cap|weight 0|phase counts" logs/${TAG}_iter0_train.txt; tail -2 logs/${TAG}_iter0_train.txt | cut -c1-600
DAG=""; PREV=data/${TAG}_iter0.pt
for r in 1 2; do
  echo "[$(ts)] $TAG DAgger $r (policy $PREV)"
  python gen_s.py --episodes 1000 --seed0 $((42000000 + 1000000 * r + 100000 * SD)) --map_frac 0.15 --fams $FAMS --policy $PREV --procs $P \
    --out data/${TAG}_d$r.npz > logs/${TAG}_d${r}.txt 2>&1 || fail D$r
  python -c "import json; d=json.load(open('data/${TAG}_d${r}_info.json')); print('man share', round(100*d['man_samples']/d['samples'],1), '% skipped', len(d['skipped']))"
  DAG=$DAG,data/${TAG}_d$r.npz
  echo "[$(ts)] $TAG iter$r train"
  python train_s.py --data $OLD,$POST$DAG,data/s7_d0.npz --out data/${TAG}_iter$r.pt --init $PREV --recent 2 \
    --lr 4e-4 --epochs 3 --max_steps 1500 --minutes 14 --threads $T --seed $SD $W > logs/${TAG}_iter${r}_train.txt 2>&1 || fail iter$r
  grep -E "share|phase counts" logs/${TAG}_iter${r}_train.txt; tail -2 logs/${TAG}_iter${r}_train.txt | cut -c1-600
  echo "[$(ts)] $TAG iter$r gate eval"
  bash gate_eval8.sh ${TAG}_iter$r data/${TAG}_iter$r.pt $P logs || fail gate$r
  python gate2.py clo data/eval_s/${TAG}_iter$r.json data/eval_s/s2_ref8.json | sed "s/^/[${TAG}_iter$r] /"
  PREV=data/${TAG}_iter$r.pt
done
echo "[$(ts)] PIPELINE DONE $TAG"
