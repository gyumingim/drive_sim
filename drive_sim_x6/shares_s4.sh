#!/bin/bash
# expected loss shares of s4 iterK (same flags as run_s4.sh; dry run, no training). Usage: bash shares_s4.sh K
cd "$(dirname "$0")"; R=../drive_sim/data; X=../drive_sim_x/data; X5=../drive_sim_x5/data
OLD="$R/r4_d0.npz,$R/r4_d1.npz,$R/r4_d2.npz,$X/s1_d0.npz,$X/s1_d1.npz,$X/s1_d2.npz,$X/s2_d0.npz,$X/s2_d1.npz,$X/s2_d2.npz,$X/s3_d0.npz,$X/s3_d1.npz,$X/s3_d2.npz"
NEW=$X5/s4_d0.npz; for i in $(seq 1 $1); do NEW=$NEW,$X5/s4_d$i.npz; done
python train_s.py --data $OLD,$NEW --out data/dry.pt --init $X/student_s2.pt --borrow_weight 6 --man_weight 8 --recent 1 --recent_frac 0.5 --threads 2 --drop_old_src obs --old_files 9 --drop_old_man 12 --dry 1 2>&1 | grep "expected loss share" | sed "s/^/s4 iter$1 /"
