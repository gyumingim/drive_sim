#!/bin/bash
# r2 STEP 2 data: obstacle DAgger from r1b states (r1b_s0/s1/s2 drive, expert labels), training-range layouts (held=False), fresh seeds 91.0M/91.1M/91.2M.
# Idempotent: existing npz are skipped.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 DUAL11=1 STUCK_CUT=100
for k in 0 1 2; do
  f=data/r2o_d$k.npz
  if [ -f $f ]; then echo "[$(date +%T)] skip $f" >> logs/pipe_gen_r2.txt; continue; fi
  echo "[$(date +%T)] gen $f policy r1b_s$k" >> logs/pipe_gen_r2.txt
  python gen_s.py --episodes 400 --seed0 $((91000000 + 100000 * k)) --every 2 --levels 0 --map_frac 0 --fams obs --policy data/r1b_s$k.pt --procs 10 --out $f > logs/gen_r2o_d$k.txt 2>&1
  rc=$?
  if [ $rc -ne 0 ] || [ ! -f $f ]; then echo "[$(date +%T)] FAILED $f rc=$rc" >> logs/pipe_gen_r2.txt; exit 1; fi
done
echo "[$(date +%T)] GEN DONE" >> logs/pipe_gen_r2.txt
