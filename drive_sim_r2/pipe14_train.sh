#!/bin/bash
# cyc14 training rounds of 2 (decisions.md 2, 02:03 change): (R0,B0) (F0,G0) (B1,F1) (G1,B2) (F2) ; G = 2 seeds (compute projection, before any result)
# R0 was started by the first version of this pipe at 02:01:12; this version starts B0 and continues.
cd "$(dirname "$0")"
FM=$(python -c "import json;print(json.load(open('logs/match14_F.json'))['chosen'])"); GM=$(python -c "import json;print(json.load(open('logs/match14_G.json'))['chosen'])")
mult() { case $1 in R) echo "";; B) echo "uns=0.9";; F) echo "$FM";; G) echo "$GM";; esac; }
one() { ARM=$1 SEED=$2 SRC_MULT="$(mult $1)" THREADS=6 MIN=45 bash run_c14.sh > logs/run_${1}${2}.txt 2>&1; }
waitrun() { until grep -q "DONE\|FAILED" logs/run_$1.txt 2>/dev/null; do sleep 20; done; }
echo "train R0 B0|05:30" > logs/phase.txt
one B 0 & P2=$!
waitrun R0; wait $P2
echo "[$(date +%T)] round R0 B0 done: $(tail -n1 logs/run_R0.txt) | $(tail -n1 logs/run_B0.txt)"
for pair in "F0 G0" "B1 F1" "G1 B2" "F2"; do
  set -- $pair; A=$1; Bb=${2:-}
  echo "train $A ${Bb}|05:30" > logs/phase.txt
  one ${A:0:1} ${A:1:1} & P1=$!
  if [ -n "$Bb" ]; then sleep 45; one ${Bb:0:1} ${Bb:1:1} & P2=$!; wait $P2; fi
  wait $P1
  echo "[$(date +%T)] round $pair done: $(tail -n1 logs/run_${A}.txt) | $( [ -n "$Bb" ] && tail -n1 logs/run_${Bb}.txt)"
done
echo "[$(date +%T)] TRAIN PIPE DONE"
