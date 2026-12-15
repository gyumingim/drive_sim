cd "$(dirname "$0")"
until grep -q DIAG4_DONE logs/diag4.txt; do sleep 5; done
for m in s2_ref9=../drive_sim_x/data/student_s2.pt s7_x9=../drive_sim_x8/data/student_s7.pt s7s0_iter2_x9=../drive_sim_x8/data/s7s0_iter2.pt s7s1_iter2_x9=../drive_sim_x8/data/s7s1_iter2.pt; do
  n=${m%%=*}; f=${m#*=}; echo "[$(date +%T)] $n"; NIGHT=0 bash gate_eval9.sh $n $f ${GP:-4} logs || echo "FAILED $n"
done
echo GATE_REFS_DONE
