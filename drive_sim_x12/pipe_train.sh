#!/bin/bash
# cyc11: scale seed 0 once c11_x2 exists, then seed 1 of all three arms after round A. Logs logs/pipe_train.txt
cd "$(dirname "$0")"
until grep -q seconds logs/c11_x2.txt 2>/dev/null; do sleep 15; done
ARM=scale SEED=0 bash run_c11.sh > logs/run_scale0.txt 2>&1 & P3=$!
until grep -q "DONE\|FAILED" logs/run_ctl0.txt && grep -q "DONE\|FAILED" logs/run_fix0.txt; do sleep 15; done
echo "[$(date +%T)] round A ctl/fix done"; cat logs/run_ctl0.txt logs/run_fix0.txt | cut -c1-200
python st.py 3-train "seed 1 ctl/fix training + scale s0" "round A ctl/fix done" "~20:45"
ARM=ctl SEED=1 bash run_c11.sh > logs/run_ctl1.txt 2>&1 & P4=$!
ARM=fix SEED=1 bash run_c11.sh > logs/run_fix1.txt 2>&1 & P5=$!
wait $P3; echo "[$(date +%T)] scale0 exit $?"
ARM=scale SEED=1 bash run_c11.sh > logs/run_scale1.txt 2>&1 & P6=$!
wait $P4; E4=$?; wait $P5; E5=$?; wait $P6; E6=$?
echo "[$(date +%T)] seed1 exits ctl=$E4 fix=$E5 scale=$E6"
echo "[$(date +%T)] TRAIN PIPE DONE"
