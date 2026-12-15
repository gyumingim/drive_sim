#!/bin/bash
# r3 pipeline: perceived inputs (90 m, occlusion, 1 s memory) + dead-zone controller + speed noise/dropout + start-moving upweight + DAgger x2
set -e
V=90,24,60
COMMON="--view $V --perceived 1 --speed_noise 0.3 --speed_drop 0.1 --upweight 5"
echo "[$(date +%T)] D0 expert data"; python gen_data.py --episodes 3000 --seed0 0 --view $V,1 --out data/r3_d0.npz > data/r3_d0_log.txt 2>&1
echo "[$(date +%T)] iter0 train"; python train.py --data data/r3_d0.npz --out data/student_r3_iter0.pt --epochs 6 --max_steps 3400 --minutes 13 $COMMON > data/r3_iter0_train.txt 2>&1
python eval.py --ckpt data/student_r3_iter0.pt --tag r3_iter0 --export 0 2>&1 | grep EVAL
echo "[$(date +%T)] DAgger 1 rollouts"; python gen_data.py --episodes 1500 --seed0 5000 --view $V,1 --policy data/student_r3_iter0.pt --out data/r3_d1.npz > data/r3_d1_log.txt 2>&1
echo "[$(date +%T)] iter1 train"; python train.py --data data/r3_d0.npz,data/r3_d1.npz --out data/student_r3_iter1.pt --init data/student_r3_iter0.pt --lr 5e-4 --epochs 3 --max_steps 2500 --minutes 9.5 $COMMON > data/r3_iter1_train.txt 2>&1
python eval.py --ckpt data/student_r3_iter1.pt --tag r3_iter1 --export 0 2>&1 | grep EVAL
echo "[$(date +%T)] DAgger 2 rollouts"; python gen_data.py --episodes 1500 --seed0 7000 --view $V,1 --policy data/student_r3_iter1.pt --out data/r3_d2.npz > data/r3_d2_log.txt 2>&1
echo "[$(date +%T)] iter2 train"; python train.py --data data/r3_d0.npz,data/r3_d1.npz,data/r3_d2.npz --out data/student_r3_iter2.pt --init data/student_r3_iter1.pt --lr 5e-4 --epochs 3 --max_steps 2500 --minutes 9.5 $COMMON > data/r3_iter2_train.txt 2>&1
python eval.py --ckpt data/student_r3_iter2.pt --tag r3_iter2 --export 0 2>&1 | grep EVAL
echo "[$(date +%T)] PIPELINE DONE"
