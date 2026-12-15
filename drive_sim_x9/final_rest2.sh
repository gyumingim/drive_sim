cd "$(dirname "$0")"
# wait for the orphaned s7 old-seed eval (started 14:04 before the student_s cache fix) to finish
until grep -q "EVAL\|Error" logs/old9_s7.txt 2>/dev/null; do sleep 10; done
one() { n=$1; f=$2; s0=$3; tg=$4; echo "[$(date +%T)] $n $s0"; python scen_eval.py --student "$f" --name ${n}_${tg} --suite scen --scen_seed0 $s0 --n_scen 200 --procs 15 > logs/${tg}_${n}.txt 2>&1 && echo "ok $n $tg" || echo "FAILED $n $tg"; }
one s8s0 data/s8s0.pt 910000 final9
one s8s1 data/s8s1.pt 910000 final9
one s7s0_iter2 ../drive_sim_x8/data/s7s0_iter2.pt 910000 final9
one s7s1_iter2 ../drive_sim_x8/data/s7s1_iter2.pt 910000 final9
one s8s0 data/s8s0.pt 900100 old9
one s8s1 data/s8s1.pt 900100 old9
one s7s0_iter2 ../drive_sim_x8/data/s7s0_iter2.pt 900100 old9
grep -q "EVAL" logs/old9_s7.txt || one s7 ../drive_sim_x8/data/student_s7.pt 900100 old9
echo FINAL_REST2_DONE
