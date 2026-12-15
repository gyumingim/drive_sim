cd "$(dirname "$0")"
until grep -q "FINAL EVAL DONE" logs/final9_a.txt; do sleep 10; done
MODELS="s8s0=data/s8s0.pt s8s1=data/s8s1.pt s7s0_iter2=../drive_sim_x8/data/s7s0_iter2.pt s7s1_iter2=../drive_sim_x8/data/s7s1_iter2.pt" SEED0=910000 TAG=final9 PROCS=${P:-14} bash final_eval9.sh
MODELS="s7=../drive_sim_x8/data/student_s7.pt s8s0=data/s8s0.pt s8s1=data/s8s1.pt s7s0_iter2=../drive_sim_x8/data/s7s0_iter2.pt" SEED0=900100 TAG=old9 PROCS=${P:-14} bash final_eval9.sh
echo FINAL_REST_DONE
