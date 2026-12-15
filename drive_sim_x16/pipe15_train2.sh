#!/bin/bash
# cyc15 training, restart 04:56 (first pipe: match15 crashed on the max_share abort of the unmatched H dry run, H0 started without src_mult and was killed
# within 2 min, before any step result). F3 (started 04:52 by the first pipe) keeps running. Here: match15 (dry only) -> share table + snapshot -> H0..H4, 2 slots.
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
FM=$(python -c "import json;print(json.load(open('../drive_sim_x14/logs/match14_F.json'))['chosen'])")
one() { ARM=$1 SEED=$2 SRC_MULT="$3" THREADS=6 MIN=45 bash run_c15.sh > logs/run_c15${1,,}_s$2.txt 2>&1; }
FMULT="$FM" python match15.py H 5 > logs/match15_H_out.txt 2>&1
HM=$(python -c "import json;print(json.load(open('logs/match15_H.json'))['chosen'])") || { echo "MATCH FAILED"; exit 1; }
[ -n "$HM" ] || { echo "MATCH EMPTY"; exit 1; }
echo "[$(date +%T)] H src_mult $HM"
python share15.py >> logs/pipe15_share.txt 2>&1 || { echo "SHARE FAILED"; exit 1; }
cp decisions.md logs/decisions_snapshot_$(date +%H%M%S).md
echo "[$(date +%T)] share table appended + snapshot"
busy() { local n=0; grep -q "DONE\|FAILED" logs/run_c15f_s3.txt 2>/dev/null || n=1; echo $n; }
running=$(busy); pids=()
for i in 0 1 2 3 4; do
  while :; do
    r=$(busy); for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && r=$((r + 1)); done
    [ $r -lt 2 ] && break; sleep 20
  done
  if [ $i = 4 ] && [[ "$(date +%H%M)" > "0650" ]]; then echo "[$(date +%T)] H4 dropped (start after 06:50)"; printf "DROPPED\nFAILED dropped\n" > logs/run_c15h_s4.txt; break; fi
  echo "train H$i|$(date +%T)" > logs/phase.txt
  one H $i "$HM" & pids+=($!)
  echo "[$(date +%T)] H$i started"; sleep 30
done
wait
echo "[$(date +%T)] TRAIN PIPE DONE"
