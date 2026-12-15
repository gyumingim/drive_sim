#!/bin/bash
# cyc15 training (decisions.md 04:48): 2 slots. Slot A: F3 at once. Slot B: F dry (target shares) -> match15 H (dry only) -> share table appended to
# decisions.md + snapshot -> then H0..H4 fill whichever slot is free. H4 dropped if it cannot start by 06:50.
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
FM=$(python -c "import json;print(json.load(open('../drive_sim_x14/logs/match14_F.json'))['chosen'])")
one() { ARM=$1 SEED=$2 SRC_MULT="$3" THREADS=6 MIN=45 bash run_c15.sh > logs/run_c15${1,,}_s$2.txt 2>&1; }
echo "[$(date +%T)] F src_mult $FM"
one F 3 "$FM" & PA=$!
echo "[$(date +%T)] F3 started"
ARM=F SEED=0 DRY=1 SRC_MULT="$FM" bash run_c15.sh > logs/c15f_dry_run.txt 2>&1
cp logs/c15f_s0_dry.txt logs/c15f_s0_dry_target.txt
FMULT="$FM" python match15.py H 4 > logs/match15_H_out.txt 2>&1
HM=$(python -c "import json;print(json.load(open('logs/match15_H.json'))['chosen'])")
echo "[$(date +%T)] H src_mult $HM"
python share15.py >> logs/pipe15_share.txt 2>&1
cp decisions.md logs/decisions_snapshot_$(date +%H%M%S).md
echo "[$(date +%T)] share table appended + snapshot"
running=1   # F3
for i in 0 1 2 3 4; do
  if [ $running -ge 2 ]; then wait -n; running=$((running - 1)); fi
  if [ $i = 4 ] && [[ "$(date +%H%M)" > "0650" ]]; then echo "[$(date +%T)] H4 dropped (start after 06:50)"; echo "DROPPED" > logs/run_c15h_s4.txt; echo "FAILED dropped" >> logs/run_c15h_s4.txt; break; fi
  echo "train H$i|$(date +%T)" > logs/phase.txt
  one H $i "$HM" &
  echo "[$(date +%T)] H$i started"; running=$((running + 1)); sleep 30
done
wait
echo "[$(date +%T)] TRAIN PIPE DONE"
